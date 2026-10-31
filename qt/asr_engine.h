#pragma once

#include <QByteArray>
#include <QObject>
#include <QString>
#include <QStringList>
#include <QVariantList>

#include <atomic>
#include <mutex>
#include <thread>

struct SherpaOnnxOfflinePunctuation;
struct SherpaOnnxOnlineRecognizer;
struct SherpaOnnxOnlineStream;
class QFile;
class QProcess;

// Where the two model archives come from; shared with the "missing models"
// prompt in main.cpp.
inline constexpr auto kAsrModelUrl =
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-streaming-paraformer-bilingual-zh-en.tar.bz2";
inline constexpr auto kPunctuationModelUrl =
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/punctuation-models/"
    "sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12-int8.tar.bz2";

// In-process sherpa-onnx streaming Paraformer. Owns the recognizer, the
// microphone/system-output capture and the punctuation model; results are
// delivered through signals from a worker thread.
class AsrEngine : public QObject {
  Q_OBJECT

 public:
  AsrEngine(QString project, QString file, QString source, int threads, bool realtime,
            QObject *parent = nullptr);
  ~AsrEngine() override;

  void launch();  // start the worker thread (loads models once)
  void start();   // begin capturing
  void stop();    // stop capturing, flush the tail
  void setSource(const QString &id);
  void close();   // stop the worker and free the models

 signals:
  void ready();
  void sourcesReady(const QVariantList &items);
  void stateChanged(bool running);
  void partial(const QString &text);
  void finalText(const QString &text);
  void stats(double audio, double decode, double rtf);
  void failed(const QString &message);
  // Emitted instead of failed() when model files are absent: the UI turns it
  // into a download prompt.
  void modelsMissing(const QString &project, const QStringList &paths);

 private:
  void run();
  bool loadModels();
  void startCapture();
  void stopCapture();
  void decodeChunk(const QByteArray &pcm);
  void flushStream();
  bool readChunk(QByteArray &out, bool &eof);
  QVariantList listSources() const;
  QString punctuate(const QString &text) const;

  const QString project_, file_;
  const int threads_;
  const bool realtime_;

  std::thread thread_;
  std::mutex mutex_;
  std::atomic<bool> wantQuit_{false};
  std::atomic<bool> wantStart_{false};
  std::atomic<bool> wantStop_{false};
  bool sourceDirty_ = false;   // guarded by mutex_
  QString pendingSource_;      // guarded by mutex_

  const SherpaOnnxOnlineRecognizer *recognizer_ = nullptr;
  const SherpaOnnxOnlineStream *stream_ = nullptr;
  const SherpaOnnxOfflinePunctuation *punctuator_ = nullptr;

  // Capture state, worker thread only.
  QString source_;
  QProcess *parec_ = nullptr;
  QFile *wav_ = nullptr;
  QByteArray wavPcm_;
  QByteArray parecBuf_;
  qint64 wavPos_ = 0;
  bool running_ = false;
  double audioS_ = 0;
  double decodeS_ = 0;
  QString lastRaw_;
  QString shownPartial_;
  int stableCount_ = 0;
  QString punctCacheText_;
  QString punctCacheResult_;
  QString lastFinal_;
};
