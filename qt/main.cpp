// X-ASR live caption overlay: QML view over an in-process sherpa-onnx
// recognizer (see asr_engine.cpp). The model loads once; stop/start only
// restarts the capture. Text is one flow: finalized text stays, the
// in-progress tail follows in a lighter colour.
//
//   paraformer-caption [--project DIR] [--file WAV] [--source NAME]
//                      [--threads N] [--realtime] [--run-seconds S] [--shot PNG]

#include <QCommandLineParser>
#include <QDBusConnection>
#include <QDBusInterface>
#include <QDBusMessage>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QGuiApplication>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QQuickWindow>
#include <QStandardPaths>
#include <QStringList>
#include <QTextStream>
#include <QTimer>
#include <QVariantList>
#include <QVariantMap>
#include <utility>

#include "asr_engine.h"

namespace {
// Kept in sync with the QML window title; KWin scripts match on it.
constexpr auto kCaption = "X-ASR 实时字幕";

bool endsWord(const QString &s, bool left) {
  if (s.isEmpty()) return false;
  const QChar c = left ? s.front() : s.back();
  return c.isLetterOrNumber() && c.unicode() < 128;
}
bool endsSentencePunct(const QString &s) {
  if (s.isEmpty()) return false;
  const QChar c = s.back();
  return c == u'.' || c == u'!' || c == u'?' || c == u',' || c == u';' || c == u':';
}
QString joinWords(const QString &a, const QString &b) {
  if (a.isEmpty()) return b;
  if (b.isEmpty()) return a;
  const bool space = (endsWord(a, false) && endsWord(b, true)) ||
                     (endsSentencePunct(a) && endsWord(b, true));
  return space ? a + ' ' + b : a + b;
}
}  // namespace

class CaptionBackend : public QObject {
  Q_OBJECT
  Q_PROPERTY(QString html READ html NOTIFY textChanged)
  Q_PROPERTY(QString plainText READ plainText NOTIFY textChanged)
  Q_PROPERTY(bool running READ running NOTIFY runningChanged)
  Q_PROPERTY(QString status READ status NOTIFY statusChanged)
  Q_PROPERTY(QVariantList sources READ sources NOTIFY sourcesChanged)
  Q_PROPERTY(QString source READ source NOTIFY sourceChanged)
  Q_PROPERTY(QString partialColor READ partialColor WRITE setPartialColor)
  Q_PROPERTY(bool pinned READ pinned NOTIFY pinnedChanged)
  Q_PROPERTY(bool needsModels READ needsModels NOTIFY needsModelsChanged)
  Q_PROPERTY(QString modelsHint READ modelsHint NOTIFY modelsHintChanged)
  Q_PROPERTY(QString asrModelUrl READ asrModelUrl CONSTANT)

 public:
  explicit CaptionBackend(QObject *parent = nullptr) : QObject(parent) {}

  void configure(QString project, QString file, QString source, int threads, bool realtime) {
    project_ = std::move(project);
    file_ = std::move(file);
    source_ = std::move(source);
    threads_ = threads;
    realtime_ = realtime;
  }

  void launch() {
    if (engine_) return;
    engine_ = new AsrEngine(project_, file_, source_, threads_, realtime_, this);
    connect(engine_, &AsrEngine::ready, this, [this] {
      setStatus(tr("模型已加载 · 就绪"));
      start();  // capture right away; stop/start keeps the model warm
    });
    connect(engine_, &AsrEngine::sourcesReady, this, [this](const QVariantList &list) {
      sources_ = list;
      emit sourcesChanged();
      if (source_.isEmpty() && !list.isEmpty()) {
        QString pick = list.first().toMap().value("id").toString();
        for (const auto &v : list)
          if (v.toMap().value("default").toBool()) {
            pick = v.toMap().value("id").toString();
            break;
          }
        source_ = pick;
        emit sourceChanged();
      }
    });
    connect(engine_, &AsrEngine::stateChanged, this, [this](bool running) {
      running_ = running;
      emit runningChanged();
      setStatus(running_ ? tr("识别中…") : tr("已停止 · 模型仍在内存"));
    });
    connect(engine_, &AsrEngine::partial, this, [this](const QString &text) {
      partial_ = text;
      emit textChanged();
    });
    connect(engine_, &AsrEngine::finalText, this, [this](const QString &text) {
      if (text.isEmpty()) return;
      confirmed_ = joinWords(confirmed_, text);
      partial_.clear();
      emit textChanged();
    });
    connect(engine_, &AsrEngine::stats, this, [this](double audio, double, double rtf) {
      if (running_)
        setStatus(tr("音频 %1 s · RTF %2").arg(audio, 0, 'f', 1).arg(rtf, 0, 'f', 3));
    });
    connect(engine_, &AsrEngine::failed, this, [this](const QString &message) {
      setStatus(tr("错误：%1").arg(message));
    });
    connect(engine_, &AsrEngine::modelsMissing, this,
            [this](const QString &project, const QStringList &missing) {
      needsModels_ = true;
      // Every missing file at once, named relative to the models directory.
      const QString prefix = project + QStringLiteral("/models/");
      QStringList names;
      for (const auto &path : missing) names << path.mid(prefix.size());
      modelsHint_ = tr("缺少 %1 —— 把模型放进 %2/models/x-asr/ 后重启")
                        .arg(names.join(QStringLiteral("、")), project);
      emit modelsHintChanged();
      emit needsModelsChanged();
      setStatus(tr("缺少模型"));
      // The default Qt message handler writes nothing here; print the CLI hint
      // directly so a terminal launch explains itself.
      QTextStream(stderr) << tr("缺少模型：%1\n"
                                "把模型放进 %2/models/x-asr/\n"
                                "  %3 → encoder.int8.onnx decoder.onnx "
                                "joiner.int8.onnx tokens.txt\n")
                                 .arg(missing.join(QStringLiteral("\n  ")), project,
                                      kModelUrl)
                          << Qt::endl;
    });
    setStatus(tr("正在加载模型…"));
    engine_->launch();
  }

  bool needsModels() const { return needsModels_; }
  QString modelsHint() const { return modelsHint_; }
  QString asrModelUrl() const { return QString::fromLatin1(kModelUrl); }

  // Render text without loading the model, for layout checks.
  void preview(const QString &text) {
    confirmed_ = text;
    partial_.clear();
    emit textChanged();
    setStatus(tr("文本预览"));
  }

  QString html() const {
    QString out = confirmed_.toHtmlEscaped();
    if (!partial_.isEmpty()) {
      if (!out.isEmpty() && endsWord(confirmed_, false) && endsWord(partial_, true)) out += ' ';
      out += QStringLiteral("<span style=\"color:") + partialColor_ + QStringLiteral("\">") +
             partial_.toHtmlEscaped() +
             QStringLiteral("</span>");
    }
    return out;
  }
  QString plainText() const {
    QString out = confirmed_;
    if (!partial_.isEmpty()) {
      if (!out.isEmpty() && endsWord(confirmed_, false) && endsWord(partial_, true)) out += ' ';
      out += partial_;
    }
    return out.isEmpty() ? tr("点击开始，然后说话…") : out;
  }
  bool running() const { return running_; }
  QString status() const { return status_; }
  QVariantList sources() const { return sources_; }
  QString source() const { return source_; }
  QString partialColor() const { return partialColor_; }
  bool pinned() const { return pinned_; }
  void setPartialColor(const QString &c) {
    if (c == partialColor_) return;
    partialColor_ = c;
    emit textChanged();
  }

  Q_INVOKABLE void start() {
    if (!engine_) launch();
    engine_->start();
  }
  Q_INVOKABLE void stop() {
    if (engine_) engine_->stop();
  }
  Q_INVOKABLE void selectSource(const QString &id) {
    source_ = id;
    emit sourceChanged();
    if (engine_) engine_->setSource(id);
  }
  // Wayland has no keep-above protocol, so ask KWin directly through a
  // throwaway scripting entry; the window is matched by caption.
  Q_INVOKABLE void setPinned(bool on) {
    if (on == pinned_) return;
    const QString path =
        QDir(QStandardPaths::writableLocation(QStandardPaths::TempLocation))
            .filePath(QStringLiteral("paraformer-keepabove-%1-%2.js")
                          .arg(QCoreApplication::applicationPid())
                          .arg(++pinSeq_));
    QFile script(path);
    if (!script.open(QIODevice::WriteOnly)) return setStatus(tr("无法写入置顶脚本"));
    script.write(QStringLiteral("const t = workspace.windowList().find("
                                "w => w.caption.indexOf(\"%1\") >= 0);\n"
                                "if (t) t.keepAbove = %2;\n")
                     .arg(QString::fromUtf8(kCaption), on ? "true" : "false")
                     .toUtf8());
    script.close();
    pinFiles_ << path;

    QDBusInterface kwin(QStringLiteral("org.kde.KWin"), QStringLiteral("/Scripting"),
                        QStringLiteral("org.kde.kwin.Scripting"),
                        QDBusConnection::sessionBus());
    if (!kwin.isValid()) {
      QFile::remove(path);
      return setStatus(tr("置顶需要 KWin"));
    }
    const QDBusMessage loaded = kwin.call(QStringLiteral("loadScript"), path);
    if (loaded.type() == QDBusMessage::ErrorMessage) {
      QFile::remove(path);
      return setStatus(tr("置顶失败：%1").arg(loaded.errorMessage()));
    }
    kwin.call(QStringLiteral("start"));
    pinned_ = on;
    emit pinnedChanged();
    QTimer::singleShot(3000, this, [this, path] {
      pinFiles_.removeAll(path);
      QDBusMessage unload =
          QDBusMessage::createMethodCall(QStringLiteral("org.kde.KWin"),
                                         QStringLiteral("/Scripting"),
                                         QStringLiteral("org.kde.kwin.Scripting"),
                                         QStringLiteral("unloadScript"));
      unload << path;
      QDBusConnection::sessionBus().asyncCall(unload);
      QFile::remove(path);
    });
  }
  void shutdown() {
    for (const auto &path : std::as_const(pinFiles_)) QFile::remove(path);
    pinFiles_.clear();
    if (!engine_) return;
    engine_->close();
    delete engine_;
    engine_ = nullptr;
  }

 signals:
  void textChanged();
  void runningChanged();
  void statusChanged();
  void sourcesChanged();
  void sourceChanged();
  void pinnedChanged();
  void needsModelsChanged();
  void modelsHintChanged();

 private:
  void setStatus(const QString &s) {
    if (s == status_) return;
    status_ = s;
    emit statusChanged();
  }
  QString project_, file_, source_, status_;
  QString partialColor_{QStringLiteral("#5b6b7d")};
  QString confirmed_, partial_;
  int threads_ = 2;
  bool realtime_ = false;
  bool running_ = false;
  bool pinned_ = false;
  bool needsModels_ = false;
  QString modelsHint_;
  int pinSeq_ = 0;
  QStringList pinFiles_;
  QVariantList sources_;
  AsrEngine *engine_ = nullptr;
};

int main(int argc, char **argv) {
  QGuiApplication app(argc, argv);
  QCoreApplication::setApplicationName("paraformer-caption");

  QCommandLineParser parser;
  parser.setApplicationDescription("X-ASR streaming caption overlay");
  parser.addHelpOption();
  QCommandLineOption projectOpt({"p", "project"}, "project root", "dir");
  QCommandLineOption fileOpt({"f", "file"}, "feed a wav instead of a capture device", "wav");
  QCommandLineOption sourceOpt({"s", "source"}, "PipeWire source id (default: current system output)", "id");
  QCommandLineOption threadsOpt({"t", "threads"}, "onnxruntime threads", "n", "2");
  QCommandLineOption realtimeOpt("realtime", "pace a wav like live audio");
  QCommandLineOption secondsOpt("run-seconds", "stop capturing after N seconds", "s", "0");
  QCommandLineOption alphaOpt("alpha", "initial panel opacity 0.2-1.0", "a", "0.86");
  QCommandLineOption fontSizeOpt("font-size", "initial caption font size in px", "px", "20");
  QCommandLineOption textOpt("text", "preview text instead of running the recognizer", "text");
  QCommandLineOption shotOpt("shot", "save a window screenshot and quit", "png");
  parser.addOptions({projectOpt, fileOpt, sourceOpt, threadsOpt, realtimeOpt, secondsOpt,
                     alphaOpt, fontSizeOpt, textOpt, shotOpt});
  parser.process(app);

  QString project = parser.value(projectOpt);
  if (project.isEmpty()) {
    const QDir cwd = QDir::current();
    project = QFileInfo::exists(cwd.filePath("models/x-asr/tokens.txt"))
                  ? cwd.absolutePath()
                  : QFileInfo(cwd.filePath("../models/x-asr/tokens.txt")).exists()
                        ? QFileInfo(cwd.filePath("..")).absoluteFilePath()
                        // Installed builds keep models in the user's data dir;
                        // /usr/share belongs to the package manager.
                        : QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
  }

  CaptionBackend backend;
  backend.configure(project, parser.value(fileOpt), parser.value(sourceOpt),
                    parser.value(threadsOpt).toInt(), parser.isSet(realtimeOpt));

  QQmlApplicationEngine engine;
  engine.rootContext()->setContextProperty("backend", &backend);
  engine.rootContext()->setContextProperty(
      "initialAlpha", qBound(0.0, parser.value(alphaOpt).toDouble(), 1.0));
  engine.rootContext()->setContextProperty(
      "initialFontSize", qBound(14, parser.value(fontSizeOpt).toInt(), 64));
  engine.loadFromModule("Caption", "Main");
  if (engine.rootObjects().isEmpty()) return 1;

  QObject::connect(&app, &QCoreApplication::aboutToQuit, &backend,
                   &CaptionBackend::shutdown);
  QString previewText = parser.value(textOpt);
  if (previewText.isEmpty())
    backend.launch();
  else
    backend.preview(previewText.replace("\\n", "\n"));
  QTimer::singleShot(500, &backend, [&backend] { backend.setPinned(true); });

  const int seconds = parser.value(secondsOpt).toInt();
  if (seconds > 0) QTimer::singleShot(seconds * 1000, &backend, &CaptionBackend::stop);

  const QString shot = parser.value(shotOpt);
  if (!shot.isEmpty()) {
    const int delay = seconds > 0 ? seconds * 1000 + 1500 : 8000;
    QTimer::singleShot(delay, &app, [&engine, shot] {
      if (auto *window = qobject_cast<QQuickWindow *>(engine.rootObjects().first()))
        window->grabWindow().save(shot);
      QCoreApplication::quit();
    });
  }
  return app.exec();
}

#include "main.moc"
