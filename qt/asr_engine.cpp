#include "asr_engine.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QProcess>
#include <QStringList>
#include <QVariantMap>

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>

#include "c-api.h"

namespace {
constexpr int kSampleRate = 16000;
constexpr int kChunkBytes = kSampleRate / 10 * 2;  // 100 ms of s16 mono
// Commit the current sentence once it grows past this, instead of letting it
// run forever while waiting for a pause.
constexpr int kMaxSegmentChars = 120;
using Clock = std::chrono::steady_clock;

bool hasLateSentenceEnd(const QString &text) {
  const int n = text.size();
  for (int i = 0; i + 1 < n; ++i) {
    const QChar c = text.at(i);
    const bool end = c == u'。' || c == u'！' || c == u'？' || c == u'…' ||
                     c == u'.' || c == u'!' || c == u'?';
    if (end && i >= n * 3 / 4) return true;
  }
  return false;
}

bool isCjk(QChar c) {
  const ushort u = c.unicode();
  return (u >= 0x3400 && u <= 0x4DBF) || (u >= 0x4E00 && u <= 0x9FFF) ||
         (u >= 0xF900 && u <= 0xFAFF);
}

bool isCjkPunct(QChar c) {
  static const QString kPunct = QStringLiteral("，。！？；：、（）《》〈〉【】「」『』“”‘’");
  return kPunct.contains(c);
}

bool isAsciiPunctNoLeadingSpace(QChar c) {
  return QStringLiteral(",.!?;:%)]}").contains(c);
}

// X-ASR emits BPE-level spaces. Drop the ones that only separate CJK text or
// hug punctuation; keep the ones between CJK and Latin words and inside English.
QString normalizeText(const QString &text) {
  QString out;
  out.reserve(text.size());
  for (int i = 0; i < text.size(); ++i) {
    const QChar c = text.at(i);
    if (c == u' ') {
      const QChar prev = out.isEmpty() ? QChar() : out.back();
      const QChar next = i + 1 < text.size() ? text.at(i + 1) : QChar();
      if ((isCjk(prev) && (isCjk(next) || isCjkPunct(next))) ||
          (isCjkPunct(prev) && (isCjk(next) || isCjkPunct(next))) ||
          isAsciiPunctNoLeadingSpace(next))
        continue;
    }
    out.append(c);
  }
  return out;
}

quint16 le16(const QByteArray &d, qint64 p) {
  return quint16(quint8(d[p])) | (quint16(quint8(d[p + 1])) << 8);
}
quint32 le32(const QByteArray &d, qint64 p) {
  return quint32(quint8(d[p])) | (quint32(quint8(d[p + 1])) << 8) |
         (quint32(quint8(d[p + 2])) << 16) | (quint32(quint8(d[p + 3])) << 24);
}
}  // namespace

AsrEngine::AsrEngine(QString project, QString file, QString source, int threads, int nice,
                     bool realtime, QObject *parent)
    : QObject(parent),
      project_(std::move(project)),
      file_(std::move(file)),
      threads_(threads),
      nice_(nice),
      realtime_(realtime) {
  source_ = std::move(source);
}

AsrEngine::~AsrEngine() { close(); }

void AsrEngine::launch() {
  if (thread_.joinable()) return;
  thread_ = std::thread([this] { run(); });
}

void AsrEngine::start() { wantStart_ = true; }
void AsrEngine::stop() { wantStop_ = true; }

void AsrEngine::setSource(const QString &id) {
  std::lock_guard lock(mutex_);
  pendingSource_ = id;
  sourceDirty_ = true;
}

void AsrEngine::close() {
  wantQuit_ = true;
  if (thread_.joinable()) thread_.join();
}

bool AsrEngine::loadModels() {
  const QString models = project_ + "/models/x-asr/";
  const QString enc = models + "encoder.int8.onnx";
  const QString dec = models + "decoder.onnx";
  const QString joiner = models + "joiner.int8.onnx";
  const QString tokens = models + "tokens.txt";
  QStringList missing;
  for (const auto &path : {enc, dec, joiner, tokens})
    if (!QFileInfo::exists(path)) missing << path;
  if (!missing.isEmpty()) {
    // Ready for the download: unzip straight into the printed directory.
    QDir().mkpath(models);
    emit modelsMissing(project_, missing);
    return false;
  }

  SherpaOnnxOnlineRecognizerConfig cfg;
  std::memset(&cfg, 0, sizeof(cfg));
  const QByteArray encU8 = enc.toUtf8();
  const QByteArray decU8 = dec.toUtf8();
  const QByteArray joinerU8 = joiner.toUtf8();
  const QByteArray tokensU8 = tokens.toUtf8();
  cfg.feat_config.sample_rate = kSampleRate;
  cfg.feat_config.feature_dim = 80;
  cfg.model_config.transducer.encoder = encU8.constData();
  cfg.model_config.transducer.decoder = decU8.constData();
  cfg.model_config.transducer.joiner = joinerU8.constData();
  cfg.model_config.tokens = tokensU8.constData();
  cfg.model_config.model_type = "zipformer2";
  cfg.model_config.num_threads = threads_;
  cfg.model_config.provider = "cpu";
  cfg.decoding_method = "greedy_search";
  cfg.enable_endpoint = 1;
  cfg.rule1_min_trailing_silence = 2.4f;
  cfg.rule2_min_trailing_silence = 1.2f;
  cfg.rule3_min_utterance_length = 20.0f;

  // The const char* fields above must outlive the call only.
  recognizer_ = SherpaOnnxCreateOnlineRecognizer(&cfg);
  if (!recognizer_) {
    emit failed(tr("识别器初始化失败"));
    return false;
  }
  return true;
}

void AsrEngine::run() {
  // Keep the recognizer and its ORT pool below the compositor/video when the
  // machine is busy. POSIX nice is per-thread on Linux, and threads created
  // afterwards (ORT) inherit it.
  if (nice_ > 0) setpriority(PRIO_PROCESS, 0, nice_);
  if (!loadModels()) return;
  emit ready();

  const QVariantList sources = listSources();
  emit sourcesReady(sources);
  {
    std::lock_guard lock(mutex_);
    if (sourceDirty_) {
      source_ = pendingSource_;
      sourceDirty_ = false;
    }
    if (source_.isEmpty()) {
      for (const auto &v : sources)
        if (v.toMap().value("default").toBool()) {
          source_ = v.toMap().value("id").toString();
          break;
        }
    }
  }

  auto lastStats = Clock::now();
  while (!wantQuit_) {
    const bool doStart = wantStart_.exchange(false);
    const bool doStop = wantStop_.exchange(false);
    bool dirty = false;
    QString next;
    {
      std::lock_guard lock(mutex_);
      dirty = sourceDirty_;
      sourceDirty_ = false;
      next = pendingSource_;
    }
    if (dirty) {
      source_ = next;
      if (running_) {
        stopCapture();
        startCapture();
      }
    }
    if (doStop) stopCapture();
    if (doStart && !running_) startCapture();

    if (!running_) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      continue;
    }

    QByteArray chunk;
    bool eof = false;
    if (!readChunk(chunk, eof)) {
      if (eof) stopCapture();
      continue;
    }
    if (!chunk.isEmpty()) decodeChunk(chunk);

    const auto now = Clock::now();
    if (now - lastStats > std::chrono::seconds(1)) {
      lastStats = now;
      emit stats(audioS_, decodeS_, decodeS_ / std::max(audioS_, 1e-9));
    }
  }

  stopCapture();
  if (stream_) {
    SherpaOnnxDestroyOnlineStream(stream_);
    stream_ = nullptr;
  }
  if (recognizer_) {
    SherpaOnnxDestroyOnlineRecognizer(recognizer_);
    recognizer_ = nullptr;
  }
}

void AsrEngine::startCapture() {
  if (running_) return;
  stream_ = SherpaOnnxCreateOnlineStream(recognizer_);
  audioS_ = decodeS_ = 0;
  shownLive_.clear();
  lastFinal_.clear();
  parecBuf_.clear();
  wavPcm_.clear();
  wavPos_ = 0;

  if (!file_.isEmpty()) {
    QFile f(file_);
    if (!f.open(QIODevice::ReadOnly)) {
      emit failed(tr("打不开 %1").arg(file_));
      return;
    }
    const QByteArray data = f.readAll();
    if (data.size() < 12 || !data.startsWith("RIFF") || data.mid(8, 4) != "WAVE") {
      emit failed(tr("%1 不是 WAV").arg(file_));
      return;
    }
    quint16 channels = 0;
    quint16 bits = 0;
    quint32 rate = 0;
    for (qint64 pos = 12; pos + 8 <= data.size();) {
      const QByteArray id = data.mid(pos, 4);
      const quint32 size = le32(data, pos + 4);
      pos += 8;
      if (id == "fmt " && pos + 16 <= data.size()) {
        channels = le16(data, pos + 2);
        rate = le32(data, pos + 4);
        bits = le16(data, pos + 14);
      } else if (id == "data") {
        wavPcm_ = data.mid(pos, qMin<qint64>(size, data.size() - pos));
        break;
      }
      pos += size + (size & 1);
    }
    if (channels != 1 || bits != 16 || rate != kSampleRate) {
      emit failed(tr("%1 需要 16 kHz 单声道 16-bit").arg(file_));
      return;
    }
  } else {
    QStringList args{"--format=s16le", "--rate=16000", "--channels=1",
                     "--latency-msec=50", "--raw"};
    if (!source_.isEmpty()) args.prepend("--device=" + source_);
    parec_ = new QProcess;
    parec_->start("parec", args);
    if (!parec_->waitForStarted(3000)) {
      emit failed(tr("无法启动 parec：%1").arg(parec_->errorString()));
      delete parec_;
      parec_ = nullptr;
      return;
    }
  }

  running_ = true;
  emit stateChanged(true);
}

void AsrEngine::stopCapture() {
  if (!running_) return;
  flushStream();
  if (parec_) {
    parec_->terminate();
    if (!parec_->waitForFinished(300)) parec_->kill();
    delete parec_;
    parec_ = nullptr;
  }
  if (stream_) {
    SherpaOnnxDestroyOnlineStream(stream_);
    stream_ = nullptr;
  }
  running_ = false;
  emit stateChanged(false);
}

void AsrEngine::decodeChunk(const QByteArray &pcm) {
  if (!stream_) return;
  const int n = pcm.size() / 2;
  std::vector<float> samples(n);
  const auto *src = reinterpret_cast<const qint16 *>(pcm.constData());
  for (int i = 0; i < n; ++i) samples[i] = src[i] / 32768.0f;
  audioS_ += double(n) / kSampleRate;

  SherpaOnnxOnlineStreamAcceptWaveform(stream_, kSampleRate, samples.data(), n);
  const auto t0 = Clock::now();
  while (SherpaOnnxIsOnlineStreamReady(recognizer_, stream_))
    SherpaOnnxDecodeOnlineStream(recognizer_, stream_);
  decodeS_ += std::chrono::duration<double>(Clock::now() - t0).count();

  const SherpaOnnxOnlineRecognizerResult *r =
      SherpaOnnxGetOnlineStreamResult(recognizer_, stream_);
  const QString text = r ? normalizeText(QString::fromUtf8(r->text)) : QString();
  if (r) SherpaOnnxDestroyOnlineRecognizerResult(r);

  // Publish every hypothesis immediately; the UI replaces the live line in
  // place until this segment is committed.
  if (!text.isEmpty() && text != shownLive_) {
    shownLive_ = text;
    emit liveText(text);
  }

  const bool endpoint = SherpaOnnxOnlineStreamIsEndpoint(recognizer_, stream_) != 0;
  // Semantic segmentation: a sentence end near the tail finalizes now instead
  // of waiting for silence (Azure "Semantic" strategy).
  const bool semantic = !endpoint && text.size() >= 16 && hasLateSentenceEnd(text);
  if (endpoint || semantic || text.size() >= kMaxSegmentChars) {
    if (!text.isEmpty()) {
      lastFinal_ = text;
      emit finalText(text);
    }
    SherpaOnnxOnlineStreamReset(recognizer_, stream_);
    shownLive_.clear();
  }
}

void AsrEngine::flushStream() {
  if (!stream_) return;
  // 480 ms chunks leave the final word in the lookahead; pad a full second so
  // the last character is decoded instead of being cut at the sentence end.
  std::vector<float> silence(kSampleRate, 0.0f);
  SherpaOnnxOnlineStreamAcceptWaveform(stream_, kSampleRate, silence.data(),
                                       int(silence.size()));
  SherpaOnnxOnlineStreamInputFinished(stream_);
  while (SherpaOnnxIsOnlineStreamReady(recognizer_, stream_))
    SherpaOnnxDecodeOnlineStream(recognizer_, stream_);

  const SherpaOnnxOnlineRecognizerResult *r =
      SherpaOnnxGetOnlineStreamResult(recognizer_, stream_);
  const QString text = r ? normalizeText(QString::fromUtf8(r->text)) : QString();
  if (r) SherpaOnnxDestroyOnlineRecognizerResult(r);
  if (!text.isEmpty() && text != lastFinal_) {
    lastFinal_ = text;
    emit finalText(text);
  }
}

bool AsrEngine::readChunk(QByteArray &out, bool &eof) {
  eof = false;
  if (!file_.isEmpty()) {
    if (wavPos_ >= wavPcm_.size()) {
      eof = true;
      return false;
    }
    if (realtime_)
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const int n = int(qMin<qint64>(kChunkBytes, wavPcm_.size() - wavPos_));
    out = wavPcm_.mid(wavPos_, n);
    wavPos_ += n;
    return true;
  }

  if (!parec_) {
    eof = true;
    return false;
  }
  while (parecBuf_.size() < kChunkBytes) {
    if (wantQuit_ || wantStop_) return false;
    if (!parec_->waitForReadyRead(50)) {
      if (parec_->state() != QProcess::Running && parec_->bytesAvailable() == 0) {
        if (parecBuf_.isEmpty()) {
          eof = true;
          return false;
        }
        break;
      }
      continue;
    }
    parecBuf_ += parec_->readAllStandardOutput();
  }
  if (parecBuf_.isEmpty()) {
    eof = true;
    return false;
  }
  out = parecBuf_.left(kChunkBytes);
  parecBuf_.remove(0, out.size());
  return true;
}

QVariantList AsrEngine::listSources() const {
  QProcess p;
  p.start("pactl", {"list", "sources"});
  if (!p.waitForFinished(3000)) return {};
  const QString out = QString::fromUtf8(p.readAllStandardOutput());

  QProcess d;
  d.start("pactl", {"get-default-sink"});
  d.waitForFinished(3000);
  const QString defaultSink = QString::fromUtf8(d.readAllStandardOutput()).trimmed();

  struct Entry {
    QString id, desc;
    bool monitor = false;
  };
  std::vector<Entry> entries;
  Entry cur;
  bool have = false;
  for (const QString &raw : out.split('\n')) {
    const QString line = raw.trimmed();
    if (line.startsWith("Name:")) {
      cur = Entry{line.section(':', 1).trimmed(), {}, false};
      have = true;
    } else if (line.startsWith("Description:") && have) {
      cur.desc = line.section(':', 1).trimmed();
    } else if (line.startsWith("Monitor of Sink:") && have) {
      cur.monitor = line.section(':', 1).trimmed() != "n/a";
    } else if (line.isEmpty() && have) {
      entries.push_back(cur);
      have = false;
    }
  }
  if (have) entries.push_back(cur);

  struct Item {
    QString id, label;
    bool isDefault, monitor;
  };
  std::vector<Item> items;
  for (auto &e : entries) {
    QString label = e.desc.isEmpty() ? e.id : e.desc;
    if (label.startsWith("Monitor of ")) label.remove(0, 11);
    const bool monitor = e.monitor || e.id.endsWith(".monitor");
    const bool isDefault = monitor && e.id == defaultSink + ".monitor";
    label = (monitor ? tr("系统输出 · ") : tr("麦克风 · ")) + label;
    if (isDefault) label += tr("（当前）");
    items.push_back({e.id, label, isDefault, monitor});
  }
  std::sort(items.begin(), items.end(), [](const Item &a, const Item &b) {
    if (a.isDefault != b.isDefault) return a.isDefault;
    if (a.monitor != b.monitor) return a.monitor;
    return a.label < b.label;
  });

  QVariantList list;
  for (const auto &it : items) {
    list.append(QVariantMap{{"id", it.id}, {"label", it.label}, {"default", it.isDefault}});
  }
  return list;
}
