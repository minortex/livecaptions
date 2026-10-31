import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import org.kde.kirigami as Kirigami

Window {
    id: root
    width: 960
    height: 115
    minimumWidth: 640
    // Never smaller than one whole caption line.
    minimumHeight: root.chromeHeight + root.lineHeight + 1
                   + (root.menuOpen ? root.menuExtra : 0)
                   + (root.hintOpen ? root.hintExtra : 0)
    visible: true
    color: "transparent"
    flags: Qt.Window | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint
    title: qsTr("Paraformer 实时字幕")

    // Background only: text stays fully opaque so it never loses contrast.
    property real panelAlpha: initialAlpha
    property int fontSize: initialFontSize
    property bool hovered: hover.hovered
    // Locked hides the menu; hovering then reveals only the lock button.
    property bool locked: false
    // The bottom bar only exists while this is true; it floats over the text
    // and never takes layout space.
    property bool menuOpen: false
    onLockedChanged: if (locked) root.setMenu(false)

    // The text viewport is quantised to whole lines so the caption never shows
    // half a glyph row. FontMetrics.height does not match Text's actual line
    // spacing, so measure a one-line copy of the caption font instead.
    readonly property real lineHeight: lineProbe.implicitHeight
    // 10 px panel margins plus the two largeSpacing column margins.
    readonly property real chromeHeight: 20 + 2 * Kirigami.Units.largeSpacing
    // Space the bar takes below the panel while it is open.
    readonly property real menuExtra: menuRow.implicitHeight
                                      + 2 * Kirigami.Units.smallSpacing + 8
    // Reserve the top-right corner so full-width text never runs under the
    // action buttons.
    readonly property real actionInset: 118

    // Growing the font can push the minimum height above the current window;
    // follow it so the text area never collapses to zero lines.
    onFontSizeChanged: Qt.callLater(function() {
        const minH = root.chromeHeight + root.lineHeight + 1
        if (root.height < minH) root.height = minH
    })

    // Default window: exactly two caption lines for the initial font.
    Component.onCompleted: Qt.callLater(function() {
        if (root.lineHeight > 0)
            root.height = root.chromeHeight + 2 * root.lineHeight
    })

    // Opening the bar grows the window downwards; the panel itself keeps its
    // size, so the text does not reflow.
    function setMenu(open) {
        if (open === menuOpen) return
        if (open) {
            height = height + menuExtra
            menuOpen = true
        } else {
            menuOpen = false
            height = Math.max(minimumHeight, height - menuExtra)
        }
    }

    // Missing models: the download prompt below the bar grows the window the
    // same way, so the caption never reflows.
    property bool hintOpen: false
    readonly property real hintExtra: hintBar.implicitHeight + 8
    // Height already added for the prompt; the wrapped text can need more once
    // it knows its width, so the window follows hintExtra instead of a snapshot.
    property real hintApplied: 0
    onHintExtraChanged: applyHint()
    function applyHint() {
        if (!hintOpen) return
        const delta = hintExtra - hintApplied
        if (delta === 0) return
        hintApplied = hintExtra
        height = Math.max(minimumHeight, height + delta)
    }
    function setHint(open) {
        if (open === hintOpen) return
        if (open) {
            hintOpen = true
            applyHint()
        } else {
            hintOpen = false
            height = Math.max(minimumHeight, height - hintApplied)
            hintApplied = 0
        }
    }

    Text {
        id: lineProbe
        visible: false
        text: "中M"
        font.family: Kirigami.Theme.defaultFont.family
        font.pixelSize: root.fontSize
        font.weight: Font.Medium
        lineHeight: 1.3
    }

    readonly property color fg: Kirigami.Theme.textColor
    readonly property color dim: Qt.rgba(fg.r, fg.g, fg.b, 0.55)
    readonly property string dimCss: "rgba(" + Math.round(dim.r * 255) + ","
                                      + Math.round(dim.g * 255) + ","
                                      + Math.round(dim.b * 255) + "," + dim.a.toFixed(2) + ")"
    readonly property color shadowColor: (0.299 * fg.r + 0.587 * fg.g + 0.114 * fg.b) > 0.5
                                         ? "#000000" : "#ffffff"

    Binding {
        target: backend
        property: "partialColor"
        value: root.dimCss
    }

    Connections {
        target: backend
        function onNeedsModelsChanged() { root.setHint(backend.needsModels) }
    }

    // Soft offset behind the panel; keeps the edge readable on video without
    // asking the compositor for a shadow.
    Rectangle {
        anchors.fill: panel
        anchors.margins: -2
        anchors.topMargin: 4
        radius: panel.radius
        color: "#000000"
        opacity: 0.22 * Math.max(0, (root.panelAlpha - 0.35) / 0.65)
    }

    Rectangle {
        id: panel
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.leftMargin: 10
        anchors.rightMargin: 10
        anchors.topMargin: 10
        height: root.height - 20 - (root.menuOpen ? root.menuExtra : 0)
                - (root.hintOpen ? root.hintExtra : 0)
        radius: 5
        color: Qt.rgba(Kirigami.Theme.backgroundColor.r,
                       Kirigami.Theme.backgroundColor.g,
                       Kirigami.Theme.backgroundColor.b,
                       root.panelAlpha)

        HoverHandler { id: hover }
        DragHandler {
            target: null
            onActiveChanged: if (active) root.startSystemMove()
        }

        ColumnLayout {
            anchors.fill: parent
            anchors.margins: Kirigami.Units.largeSpacing
            spacing: Kirigami.Units.largeSpacing

            // One flow: confirmed text, then the live tail right after it.
            Item {
                id: textArea
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.rightMargin: root.actionInset

            Flickable {
                id: flick
                width: parent.width
                // Whole lines only: the leftover pixels stay blank instead of
                // slicing the next glyph row.
                height: Math.floor((parent.height + 0.5) / root.lineHeight) * root.lineHeight
                anchors.top: parent.top
                clip: true
                // Dragging anywhere moves the window; the view never scrolls by
                // hand, it follows the transcript.
                interactive: false
                contentWidth: width
                contentHeight: bodyBox.height
                boundsBehavior: Flickable.StopAtBounds

                // Snap the viewport to whole lines: never leave a sliced glyph
                // row at the top. Runs on text, width, height and font changes.
                function scrollToEnd() {
                    const lh = root.lineHeight
                    if (lh <= 0 || height <= 0) return
                    const target = Math.max(0, Math.ceil((body.implicitHeight - height) / lh) * lh)
                    contentY = Math.min(target, Math.max(0, contentHeight - height))
                }
                onHeightChanged: scrollToEnd()
                onWidthChanged: scrollToEnd()

                Item {
                    id: bodyBox
                    width: flick.width
                    readonly property real lineHeight: root.lineHeight
                    // One extra line at the bottom lets the view snap to whole
                    // lines instead of cutting the top glyph row in half.
                    height: body.implicitHeight + lineHeight

                    // A contrasting outline keeps the glyphs readable over video
                    // even when the panel is transparent. Pure QML: layer
                    // effects render blank in the software (offscreen) backend.
                    readonly property real outlineOpacity: 0.3 + 0.5 * (1 - root.panelAlpha)
                    Repeater {
                        model: [Qt.point(-1, 0), Qt.point(1, 0), Qt.point(0, -1),
                                Qt.point(0, 1), Qt.point(1, 1)]
                        Text {
                            x: modelData.x
                            y: modelData.y
                            width: bodyBox.width
                            textFormat: Text.PlainText
                            text: backend.plainText
                            color: root.shadowColor
                            opacity: bodyBox.outlineOpacity
                            font: body.font
                            wrapMode: Text.Wrap
                            lineHeight: body.lineHeight
                        }
                    }

                    Text {
                        id: body
                        width: parent.width
                        textFormat: Text.RichText
                        text: backend.html.length > 0
                              ? backend.html
                              : "<span style='color:" + root.dimCss + "'>" + qsTr("点击开始，然后说话…") + "</span>"
                        color: root.fg
                        font.family: Kirigami.Theme.defaultFont.family
                        font.pixelSize: root.fontSize
                        font.weight: Font.Medium
                        wrapMode: Text.Wrap
                        lineHeight: 1.3
                        onImplicitHeightChanged: flick.scrollToEnd()
                    }
                }

                Connections {
                    target: backend
                    function onTextChanged() { flick.scrollToEnd() }
                }
            }
            }

        }

        // The bottom bar floats over the text and never takes layout space.
        // Opened from the gear button in the bottom-right corner.
        Rectangle {
            id: menuBar
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.top: parent.bottom
            anchors.leftMargin: Kirigami.Units.largeSpacing
            anchors.rightMargin: root.actionInset
            anchors.topMargin: 4
            height: menuRow.implicitHeight + 2 * Kirigami.Units.smallSpacing
            radius: 5
            color: Kirigami.Theme.backgroundColor
            border.width: 1
            border.color: Qt.rgba(root.fg.r, root.fg.g, root.fg.b, 0.12)
            visible: root.menuOpen
            z: 1

            RowLayout {
                id: menuRow
                anchors.fill: parent
                anchors.margins: Kirigami.Units.smallSpacing
                spacing: Kirigami.Units.smallSpacing

                ComboBox {
                    id: sourceBox
                    Layout.fillWidth: true
                    Layout.minimumWidth: 160
                    Layout.maximumWidth: 340
                    model: backend.sources
                    textRole: "label"
                    valueRole: "id"
                    onActivated: backend.selectSource(currentValue)
                }
                Text {
                    text: qsTr("字号")
                    color: root.dim
                    font.pixelSize: Math.round(Kirigami.Units.gridUnit * 0.65)
                }
                Slider {
                    id: fontSlider
                    Layout.preferredWidth: 88
                    from: 14
                    to: 64
                    value: root.fontSize
                    onMoved: root.fontSize = Math.round(value)
                }
                Text {
                    text: root.fontSize
                    color: root.dim
                    font.pixelSize: Math.round(Kirigami.Units.gridUnit * 0.65)
                }
                Text {
                    text: qsTr("透明度")
                    color: root.dim
                    font.pixelSize: Math.round(Kirigami.Units.gridUnit * 0.65)
                }
                Slider {
                    id: alphaSlider
                    Layout.preferredWidth: 88
                    from: 0.0
                    to: 1.0
                    value: root.panelAlpha
                    onMoved: root.panelAlpha = value
                }
                Text {
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    visible: root.width > 780
                    text: backend.status
                    color: root.dim
                    font.pixelSize: Math.round(Kirigami.Units.gridUnit * 0.65)
                    elide: Text.ElideRight
                }
                Button {
                    text: backend.running ? qsTr("停止") : qsTr("开始")
                    onClicked: backend.running ? backend.stop() : backend.start()
                }
            }
        }

        // Download prompt for a fresh install without models. Real buttons
        // rather than rich-text links: links inside Text are fiddly to hit in a
        // frameless, drag-anywhere window.
        Rectangle {
            id: hintBar
            anchors.left: parent.left
            anchors.right: parent.right
            // menuBar keeps its height while hidden, so anchor to the panel
            // unless the bar is actually showing.
            anchors.top: root.menuOpen ? menuBar.bottom : panel.bottom
            anchors.leftMargin: Kirigami.Units.largeSpacing
            anchors.rightMargin: root.actionInset
            anchors.topMargin: 4
            implicitHeight: hintRow.implicitHeight + 2 * Kirigami.Units.smallSpacing
            radius: 5
            color: Kirigami.Theme.backgroundColor
            border.width: 1
            border.color: Qt.rgba(root.fg.r, root.fg.g, root.fg.b, 0.12)
            visible: root.hintOpen
            z: 1

            RowLayout {
                id: hintRow
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.margins: Kirigami.Units.smallSpacing
                spacing: Kirigami.Units.smallSpacing

                Text {
                    id: hintText
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    textFormat: Text.PlainText
                    wrapMode: Text.Wrap
                    color: root.fg
                    font.pixelSize: Math.round(Kirigami.Units.gridUnit * 0.65)
                    text: backend.modelsHint
                }
                Button {
                    text: qsTr("识别模型")
                    font.pixelSize: hintText.font.pixelSize
                    onClicked: Qt.openUrlExternally(backend.asrModelUrl)
                }
                Button {
                    text: qsTr("标点模型")
                    font.pixelSize: hintText.font.pixelSize
                    onClicked: Qt.openUrlExternally(backend.punctuationModelUrl)
                }
            }
        }

        ToolButton {
            id: menuButton
            anchors.right: parent.right
            anchors.bottom: parent.bottom
            anchors.margins: 8
            z: 2
            icon.name: "configure"
            checkable: true
            checked: root.menuOpen
            visible: root.hovered && !root.locked
            onClicked: root.setMenu(checked)
            ToolTip.visible: hovered
            ToolTip.text: qsTr("控制面板")
        }

        // Top-right window actions. The lock keeps the menu out of the way:
        // while locked, hovering reveals only the lock button.
        Row {
            id: windowActions
            anchors.top: parent.top
            anchors.right: parent.right
            anchors.margins: 8
            spacing: 2
            z: 2
            opacity: root.hovered ? 1.0 : 0.0
            visible: opacity > 0.01
            Behavior on opacity { NumberAnimation { duration: 140 } }

            ToolButton {
                icon.name: root.locked ? "object-locked" : "object-unlocked"
                checkable: true
                checked: root.locked
                onClicked: root.locked = checked
                ToolTip.visible: hovered
                ToolTip.text: root.locked ? qsTr("解锁菜单") : qsTr("锁定菜单")
            }
            ToolButton {
                icon.name: "window-pin"
                checkable: true
                checked: backend.pinned
                onClicked: backend.setPinned(checked)
                visible: !root.locked
                ToolTip.visible: hovered
                ToolTip.text: backend.pinned ? qsTr("取消置顶") : qsTr("窗口置顶")
            }
            ToolButton {
                icon.name: "window-close"
                onClicked: Qt.quit()
                visible: !root.locked
                ToolTip.visible: hovered
                ToolTip.text: qsTr("关闭")
            }
        }

        // Edge/corner resize: the frameless window delegates to the compositor.
        Item {
            id: resizeLayer
            anchors.fill: parent
            z: 1
            readonly property int edge: 6
            readonly property int corner: 14

            MouseArea {
                anchors.left: parent.left
                anchors.top: parent.top
                anchors.bottom: parent.bottom
                width: resizeLayer.edge
                cursorShape: Qt.SizeHorCursor
                onPressed: root.startSystemResize(Qt.LeftEdge)
            }
            MouseArea {
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.bottom: parent.bottom
                width: resizeLayer.edge
                cursorShape: Qt.SizeHorCursor
                onPressed: root.startSystemResize(Qt.RightEdge)
            }
            MouseArea {
                anchors.top: parent.top
                anchors.left: parent.left
                anchors.right: parent.right
                height: resizeLayer.edge
                cursorShape: Qt.SizeVerCursor
                onPressed: root.startSystemResize(Qt.TopEdge)
            }
            MouseArea {
                anchors.bottom: parent.bottom
                anchors.left: parent.left
                anchors.right: parent.right
                height: resizeLayer.edge
                cursorShape: Qt.SizeVerCursor
                onPressed: root.startSystemResize(Qt.BottomEdge)
            }
            MouseArea {
                anchors.left: parent.left
                anchors.top: parent.top
                width: resizeLayer.corner
                height: resizeLayer.corner
                cursorShape: Qt.SizeFDiagCursor
                onPressed: root.startSystemResize(Qt.LeftEdge | Qt.TopEdge)
            }
            MouseArea {
                anchors.right: parent.right
                anchors.top: parent.top
                width: resizeLayer.corner
                height: resizeLayer.corner
                cursorShape: Qt.SizeBDiagCursor
                onPressed: root.startSystemResize(Qt.RightEdge | Qt.TopEdge)
            }
            MouseArea {
                anchors.left: parent.left
                anchors.bottom: parent.bottom
                width: resizeLayer.corner
                height: resizeLayer.corner
                cursorShape: Qt.SizeBDiagCursor
                onPressed: root.startSystemResize(Qt.LeftEdge | Qt.BottomEdge)
            }
            MouseArea {
                anchors.right: parent.right
                anchors.bottom: parent.bottom
                width: resizeLayer.corner
                height: resizeLayer.corner
                cursorShape: Qt.SizeFDiagCursor
                onPressed: root.startSystemResize(Qt.RightEdge | Qt.BottomEdge)
            }
        }
    }

    Connections {
        target: backend
        function onSourceChanged() {
            const i = sourceBox.indexOfValue(backend.source)
            if (i >= 0) sourceBox.currentIndex = i
        }
        function onSourcesChanged() {
            const i = sourceBox.indexOfValue(backend.source)
            if (i >= 0) sourceBox.currentIndex = i
        }
    }
}
