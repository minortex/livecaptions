#pragma once

#include <QByteArray>
#include <QObject>
#include <QString>
#include <QStringList>
#include <QVariantList>

#include <atomic>
#include <mutex>
#include <thread>

struct SherpaOnnxOnlineRecognizer;
struct SherpaOnnxOnlineStream;
class QFile;
class QProcess;

// Where the model archive comes from; shared with the "missing models" prompt
// in main.cpp.
inline constexpr auto kModelUrl =
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-"
    "2026-06-05.tar.bz2";

// In-process sherpa-onnx streaming X-ASR (zipformer2 transducer). Owns the
// recognizer and microphone/system-output capture; results are delivered
// through signals from a worker thread.
class AsrEngine : public QObject {
  Q_OBJECT

 public:
  AsrEngine(QString project, QString file, QString source, int threads, int nice,
            bool realtime, QObject *parent = nullptr);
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
  void liveText(const QString &text);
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

  const QString project_, file_;
  const int threads_;
  const int nice_;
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
  QString shownLive_;
  QString lastFinal_;
};
