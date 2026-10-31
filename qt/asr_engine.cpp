#include "asr_engine.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QProcess>
#include <QStringList>
#include <QVariantMap>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>

#include "c-api.h"

namespace {
constexpr int kSampleRate = 16000;
constexpr int kChunkBytes = kSampleRate / 10 * 2;  // 100 ms of s16 mono
// Commit the grey tail once it grows past this, instead of letting it scroll
// away while waiting for a pause.
constexpr int kMaxPartialChars = 40;
// A hypothesis must survive this many decode steps (~300 ms) before it is
// shown, so the grey text stops flickering (Azure calls this a stable partial).
constexpr int kStableUpdates = 3;
using Clock = std::chrono::steady_clock;

bool hasLateSentenceEnd(const QString &punct) {
  const int n = punct.size();
  for (int i = 0; i + 1 < n; ++i) {
    const QChar c = punct.at(i);
    if ((c == u'。' || c == u'！' || c == u'？' || c == u'…') && i >= n * 3 / 4)
      return true;
  }
  return false;
}

quint16 le16(const QByteArray &d, qint64 p) {
  return quint16(quint8(d[p])) | (quint16(quint8(d[p + 1])) << 8);
}
quint32 le32(const QByteArray &d, qint64 p) {
  return quint32(quint8(d[p])) | (quint32(quint8(d[p + 1])) << 8) |
         (quint32(quint8(d[p + 2])) << 16) | (quint32(quint8(d[p + 3])) << 24);
}
}  // namespace

AsrEngine::AsrEngine(QString project, QString file, QString source, int threads, bool realtime,
                     QObject *parent)
    : QObject(parent),
      project_(std::move(project)),
      file_(std::move(file)),
      threads_(threads),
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
  const QString models = project_ + "/models/";
  // ORT-optimised graphs start faster; the plain ones from the release archive
  // work as-is, so a fresh download needs no extra step.
  const auto pick = [&models](const char *name) {
    const QString opt = models + name + ".opt.onnx";
    return QFileInfo::exists(opt) ? opt : models + name + ".onnx";
  };
  const QString enc = pick("encoder");
  const QString dec = pick("decoder");
  const QString tokens = models + "tokens.txt";
  const QString punct = models + "punct/model.int8.onnx";
  QStringList missing;
  for (const auto &path : {enc, dec, tokens, punct})
    if (!QFileInfo::exists(path)) missing << path;
  if (!missing.isEmpty()) {
    // Ready for the download: unzip straight into the printed directory.
    QDir().mkpath(models + "punct");
    emit modelsMissing(project_, missing);
    return false;
  }

  SherpaOnnxOnlineRecognizerConfig cfg;
  std::memset(&cfg, 0, sizeof(cfg));
  const QByteArray encU8 = enc.toUtf8();
  const QByteArray decU8 = dec.toUtf8();
  const QByteArray tokensU8 = tokens.toUtf8();
  cfg.feat_config.sample_rate = kSampleRate;
  cfg.feat_config.feature_dim = 80;
  cfg.model_config.paraformer.encoder = encU8.constData();
  cfg.model_config.paraformer.decoder = decU8.constData();
  cfg.model_config.tokens = tokensU8.constData();
  cfg.model_config.num_threads = threads_;
  cfg.model_config.provider = "cpu";
  cfg.decoding_method = "greedy_search";
  cfg.enable_endpoint = 1;
  cfg.rule1_min_trailing_silence = 2.4f;
  cfg.rule2_min_trailing_silence = 0.6f;
  cfg.rule3_min_utterance_length = 20.0f;

  // The const char* fields above must outlive the call only.
  recognizer_ = SherpaOnnxCreateOnlineRecognizer(&cfg);
  if (!recognizer_) {
    emit failed(tr("识别器初始化失败"));
    return false;
  }

  SherpaOnnxOfflinePunctuationConfig pcfg;
  std::memset(&pcfg, 0, sizeof(pcfg));
  const QByteArray punctU8 = punct.toUtf8();
  pcfg.model.ct_transformer = punctU8.constData();
  pcfg.model.num_threads = threads_;
  pcfg.model.provider = "cpu";
  punctuator_ = SherpaOnnxCreateOfflinePunctuation(&pcfg);
  if (!punctuator_) {
    emit failed(tr("标点模型初始化失败"));
    return false;
  }
  return true;
}

void AsrEngine::run() {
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
  if (punctuator_) {
    SherpaOnnxDestroyOfflinePunctuation(punctuator_);
    punctuator_ = nullptr;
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
  lastRaw_.clear();
  shownPartial_.clear();
  stableCount_ = 0;
  punctCacheText_.clear();
  punctCacheResult_.clear();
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
  const QString text = r ? QString::fromUtf8(r->text) : QString();
  if (r) SherpaOnnxDestroyOnlineRecognizerResult(r);

  // Follow how long the hypothesis has been unchanged.
  if (!text.isEmpty() && text == lastRaw_) {
    ++stableCount_;
  } else {
    lastRaw_ = text;
    stableCount_ = text.isEmpty() ? 0 : 1;
  }

  // Punctuation is only recomputed when the hypothesis changes (same trick as
  // Google Live Caption's tail cache), and only stable text is displayed.
  bool havePunct = false;
  QString punctText;
  const auto punct = [&]() -> const QString & {
    if (!havePunct) {
      if (text == punctCacheText_) {
        punctText = punctCacheResult_;
      } else {
        punctText = punctuate(text);
        punctCacheText_ = text;
        punctCacheResult_ = punctText;
      }
      havePunct = true;
    }
    return punctText;
  };

  if (!text.isEmpty() && stableCount_ >= kStableUpdates && text != shownPartial_) {
    shownPartial_ = text;
    emit partial(punct());
  }

  const bool endpoint = SherpaOnnxOnlineStreamIsEndpoint(recognizer_, stream_) != 0;
  // Semantic segmentation: a sentence end near the tail of a stable segment
  // finalizes now instead of waiting for silence (Azure "Semantic" strategy).
  const bool semantic = !endpoint && stableCount_ >= kStableUpdates &&
                        text.size() >= 16 && hasLateSentenceEnd(punct());
  if (endpoint || semantic || text.size() >= kMaxPartialChars) {
    if (!text.isEmpty()) {
      lastFinal_ = text;
      emit finalText(punct());
    }
    SherpaOnnxOnlineStreamReset(recognizer_, stream_);
    lastRaw_.clear();
    shownPartial_.clear();
    stableCount_ = 0;
    punctCacheText_.clear();
    punctCacheResult_.clear();
  }
}

void AsrEngine::flushStream() {
  if (!stream_) return;
  // A 600 ms window needs the words right before it; pad like the tail of a
  // live capture so the last character is not dropped.
  std::vector<float> silence(kSampleRate * 3 / 5, 0.0f);
  SherpaOnnxOnlineStreamAcceptWaveform(stream_, kSampleRate, silence.data(),
                                       int(silence.size()));
  SherpaOnnxOnlineStreamInputFinished(stream_);
  while (SherpaOnnxIsOnlineStreamReady(recognizer_, stream_))
    SherpaOnnxDecodeOnlineStream(recognizer_, stream_);

  const SherpaOnnxOnlineRecognizerResult *r =
      SherpaOnnxGetOnlineStreamResult(recognizer_, stream_);
  const QString text = r ? QString::fromUtf8(r->text) : QString();
  if (r) SherpaOnnxDestroyOnlineRecognizerResult(r);
  if (!text.isEmpty() && text != lastFinal_) {
    lastFinal_ = text;
    emit finalText(punctuate(text));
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

QString AsrEngine::punctuate(const QString &text) const {
  if (!punctuator_) return text;
  const QByteArray in = text.toUtf8();
  const char *out = SherpaOfflinePunctuationAddPunct(punctuator_, in.constData());
  if (!out) return text;
  const QString result = QString::fromUtf8(out);
  SherpaOfflinePunctuationFreeText(out);
  return result;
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
