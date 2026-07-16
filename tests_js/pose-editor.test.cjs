const test = require("node:test");
const assert = require("node:assert/strict");
const {
  DEFAULT_POSE,
  PoseEditor,
  PoseHistory,
  clonePose,
  mirrorPose,
  scalePose,
  translatePose,
} = require("../static/pose-editor.js");


function createCanvas() {
  const listeners = {};
  const capturedPointers = new Set();
  const context = {
    arc() {},
    beginPath() {},
    fill() {},
    fillRect() {},
    lineTo() {},
    moveTo() {},
    stroke() {},
  };
  return {
    width: 512,
    height: 768,
    listeners,
    capturedPointers,
    addEventListener(name, listener) {
      listeners[name] = listener;
    },
    focus() {},
    getBoundingClientRect() {
      return {left: 0, top: 0, width: 512, height: 768};
    },
    getContext() {
      return context;
    },
    hasPointerCapture(pointerId) {
      return capturedPointers.has(pointerId);
    },
    releasePointerCapture(pointerId) {
      capturedPointers.delete(pointerId);
    },
    setPointerCapture(pointerId) {
      capturedPointers.add(pointerId);
    },
  };
}


function pointer(pointerId, clientX, clientY) {
  return {pointerId, clientX, clientY};
}


test("clonePose does not share mutable joint objects", () => {
  const cloned = clonePose(DEFAULT_POSE);
  cloned.joints.nose.x = 0;

  assert.notEqual(cloned.joints.nose.x, DEFAULT_POSE.joints.nose.x);
});


test("mirror swaps left and right names and reflects x", () => {
  const mirrored = mirrorPose(DEFAULT_POSE);

  assert.equal(
    mirrored.joints.left_wrist.x,
    1 - DEFAULT_POSE.joints.right_wrist.x
  );
  assert.equal(
    mirrored.joints.right_wrist.x,
    1 - DEFAULT_POSE.joints.left_wrist.x
  );
  assert.equal(mirrored.joints.nose.x, 1 - DEFAULT_POSE.joints.nose.x);
});


test("translation keeps the pose rigid while clamping it to the canvas", () => {
  const originalWidth =
    DEFAULT_POSE.joints.left_wrist.x - DEFAULT_POSE.joints.right_wrist.x;
  const moved = translatePose(DEFAULT_POSE, 2, -2);
  const movedWidth = moved.joints.left_wrist.x - moved.joints.right_wrist.x;

  assert.ok(Math.abs(originalWidth - movedWidth) < 1e-9);
  for (const point of Object.values(moved.joints)) {
    assert.ok(point.x >= 0 && point.x <= 1);
    assert.ok(point.y >= 0 && point.y <= 1);
  }
});


test("scale is uniform around the pose bounds center", () => {
  const scaled = scalePose(DEFAULT_POSE, 0.5);
  const before =
    DEFAULT_POSE.joints.left_wrist.x - DEFAULT_POSE.joints.right_wrist.x;
  const after = scaled.joints.left_wrist.x - scaled.joints.right_wrist.x;

  assert.ok(Math.abs(after - before * 0.5) < 1e-9);
});


test("history is bounded and supports undo and redo", () => {
  const history = new PoseHistory(DEFAULT_POSE, 3);
  history.push(translatePose(DEFAULT_POSE, 0.01, 0));
  history.push(translatePose(DEFAULT_POSE, 0.02, 0));
  history.push(translatePose(DEFAULT_POSE, 0.03, 0));
  history.push(translatePose(DEFAULT_POSE, 0.04, 0));

  assert.equal(history.undoStack.length, 3);
  assert.ok(history.undo());
  assert.ok(history.redo());
});


test("switching to person mode clears the selected joint", () => {
  const editor = new PoseEditor(createCanvas());
  editor.selectedJoint = "nose";

  editor.setMode("person");

  assert.equal(editor.selectedJoint, null);
});


test("joint drag captures the pointer and commits normalized coordinates", () => {
  const canvas = createCanvas();
  const editor = new PoseEditor(canvas);
  const nose = DEFAULT_POSE.joints.nose;

  editor.pointerDown(pointer(7, nose.x * 512, nose.y * 768));
  assert.ok(canvas.capturedPointers.has(7));
  editor.pointerMove(pointer(7, 320, 192));
  editor.pointerUp(pointer(7, 320, 192));

  assert.equal(editor.getDocument().joints.nose.x, 320 / 512);
  assert.equal(editor.getDocument().joints.nose.y, 192 / 768);
  assert.equal(editor.history.undoStack.length, 1);
  assert.ok(!canvas.capturedPointers.has(7));
});


test("person drag translates every joint as one history action", () => {
  const editor = new PoseEditor(createCanvas());
  editor.setMode("person");

  editor.pointerDown(pointer(3, 256, 384));
  editor.pointerMove(pointer(3, 281.6, 384));
  editor.pointerUp(pointer(3, 281.6, 384));

  const moved = editor.getDocument();
  for (const name of Object.keys(DEFAULT_POSE.joints)) {
    assert.ok(
      Math.abs(moved.joints[name].x - DEFAULT_POSE.joints[name].x - 0.05) <
        1e-9
    );
    assert.equal(moved.joints[name].y, DEFAULT_POSE.joints[name].y);
  }
  assert.equal(editor.history.undoStack.length, 1);
});


test("scale preview commits once and can be undone", () => {
  const editor = new PoseEditor(createCanvas());

  editor.previewScale(50);
  assert.equal(editor.history.undoStack.length, 0);
  editor.commitScale();
  assert.equal(editor.history.undoStack.length, 1);

  editor.undo();
  assert.deepEqual(editor.getDocument(), clonePose(DEFAULT_POSE));
});


test("resizing the output does not alter normalized pose coordinates", () => {
  const editor = new PoseEditor(createCanvas());
  const before = editor.getDocument();

  editor.setOutputSize(768, 512);

  assert.deepEqual(editor.getDocument(), before);
  assert.equal(editor.canvas.width, 768);
  assert.equal(editor.canvas.height, 512);
});


test("a stored pose document round-trips through load and get", () => {
  const source = translatePose(DEFAULT_POSE, 0.05, 0.02);
  const editor = new PoseEditor(createCanvas());

  editor.loadDocument(source);

  assert.deepEqual(editor.getDocument(), source);
  assert.equal(editor.history.undoStack.length, 0);
  assert.equal(editor.history.redoStack.length, 0);
});
