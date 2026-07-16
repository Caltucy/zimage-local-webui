from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]


def test_index_exposes_login_tabs_canvas_and_job_status():
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")

    for element_id in (
        "loginForm",
        "appShell",
        "textForm",
        "poseForm",
        "poseCanvas",
        "poseSubmit",
        "poseStrength",
        "poseWidth",
        "poseHeight",
        "poseUndo",
        "poseRedo",
        "poseMirror",
        "poseReset",
        "poseScale",
        "inpaintForm",
        "outpaintForm",
        "outpaintImageInput",
        "outpaintSize",
        "outpaintSubmit",
        "imageInput",
        "editorCanvas",
        "historyGrid",
        "jobPanel",
    ):
        assert f'id="{element_id}"' in html
    assert 'data-view="text"' in html
    assert 'data-view="pose"' in html
    assert 'data-view="inpaint"' in html
    assert 'data-view="outpaint"' in html
    assert 'data-view="history"' in html


def test_text_dimensions_are_width_first_and_include_presets():
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")

    assert html.index('name="width"') < html.index('name="height"')
    for value in (
        "512x512",
        "768x768",
        "1024x1024",
        "768x512",
        "512x768",
        "1024x576",
        "576x1024",
        "custom",
    ):
        assert f'value="{value}"' in html


def test_parameter_help_is_accessible_by_description_hover_and_focus():
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    css = (ROOT / "static" / "styles.css").read_text(encoding="utf-8")

    assert len(re.findall(r'data-help="[^"]+"', html)) >= 25
    script = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert 'className = "help-control"' in script
    assert 'setAttribute("aria-describedby"' in script
    assert 'role", "tooltip"' in script
    assert 'container.tagName === "LABEL"' in script
    assert "container.replaceWith(host)" in script
    assert ".help-control:hover" in css
    assert ".help-control:focus-visible" in css


def test_frontend_script_calls_public_api_and_supports_mask_history():
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    script = (ROOT / "static" / "app.js").read_text(encoding="utf-8")

    for endpoint in (
        "/api/auth/login",
        "/api/jobs/text",
        "/api/jobs/pose",
        "/api/jobs/inpaint",
        "/api/jobs/outpaint",
        "/api/jobs/",
    ):
        assert endpoint in script
    for operation in ("brush", "eraser", "invert", "undo", "redo"):
        assert operation in script
    assert "EventSource" in script
    assert "toBlob" in script
    assert "syncTextSizePreset" in script
    assert "validateGenerationSize" in script
    assert "updateOutpaintSize" in script
    assert "jobKindNames" in script
    assert 'outpaint: "扩图"' in script
    assert 'pose: "姿势控制"' in script
    assert "new PoseControl.PoseEditor" in script
    assert "controlnet_ready" in script
    assert "loadPoseFromHistory" in script
    assert "/files/control" in script
    assert "/pose" in script
    assert '<script src="/static/pose-editor.js" defer></script>' in html
    assert "const eventSource = new EventSource" in script
    assert "state.eventSource === eventSource" in script


def test_outpaint_form_exposes_expansion_and_live_validation_contract():
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")

    for name in ("left", "top", "right", "bottom"):
        assert f'name="{name}"' in html
    assert 'id="outpaintSize"' in html and 'aria-live="polite"' in html
    assert 'id="outpaintValidation"' in html and 'role="alert"' in html


def test_setup_and_start_scripts_are_present_and_start_lan_factory():
    setup = (ROOT / "setup.ps1").read_text(encoding="utf-8")
    start = (ROOT / "start.ps1").read_text(encoding="utf-8")

    assert "requirements.txt" in setup
    assert "Proxy" in setup
    assert "app.main:create_app" in start
    assert "--factory" in start
    assert "0.0.0.0" in start
    assert "app.cli" in start


def test_mobile_tabs_never_show_a_vertical_scrollbar():
    css = (ROOT / "static" / "styles.css").read_text(encoding="utf-8")

    assert "overflow-y: hidden" in css


def test_pose_editor_has_stable_responsive_canvas_contract():
    css = (ROOT / "static" / "styles.css").read_text(encoding="utf-8")
    script = (ROOT / "static" / "app.js").read_text(encoding="utf-8")

    assert ".pose-editor-layout" in css
    assert ".pose-canvas-wrap" in css
    assert "#poseCanvas" in css
    assert "aspect-ratio:" in css
    assert "--pose-ratio" in css
    assert 'setProperty("--pose-ratio"' in script
    assert "touch-action: none" in css
    assert "@media (max-width: 900px)" in css


def test_mask_preview_uses_mask_value_as_alpha_for_brush_and_eraser():
    script = (ROOT / "static" / "app.js").read_text(encoding="utf-8")

    assert 'command.tool === "eraser" ? "destination-out" : "source-over"' in script
    assert "context.clearRect(0, 0, state.maskCanvas.width, state.maskCanvas.height)" in script
    assert "data.data[index + 3] = value" in script
