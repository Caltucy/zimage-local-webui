(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  } else {
    root.PoseControl = api;
  }
})(globalThis, function () {
  "use strict";

  const JOINT_NAMES = Object.freeze([
    "nose",
    "neck",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
    "right_hip",
    "right_knee",
    "right_ankle",
    "left_hip",
    "left_knee",
    "left_ankle",
    "right_eye",
    "left_eye",
    "right_ear",
    "left_ear",
  ]);

  const LIMBS = Object.freeze([
    ["neck", "right_shoulder"],
    ["right_shoulder", "right_elbow"],
    ["right_elbow", "right_wrist"],
    ["neck", "left_shoulder"],
    ["left_shoulder", "left_elbow"],
    ["left_elbow", "left_wrist"],
    ["neck", "right_hip"],
    ["right_hip", "right_knee"],
    ["right_knee", "right_ankle"],
    ["neck", "left_hip"],
    ["left_hip", "left_knee"],
    ["left_knee", "left_ankle"],
    ["neck", "nose"],
    ["nose", "right_eye"],
    ["right_eye", "right_ear"],
    ["nose", "left_eye"],
    ["left_eye", "left_ear"],
  ]);

  const COLORS = Object.freeze([
    [255, 0, 0],
    [255, 85, 0],
    [255, 170, 0],
    [255, 255, 0],
    [170, 255, 0],
    [85, 255, 0],
    [0, 255, 0],
    [0, 255, 85],
    [0, 255, 170],
    [0, 255, 255],
    [0, 170, 255],
    [0, 85, 255],
    [0, 0, 255],
    [85, 0, 255],
    [170, 0, 255],
    [255, 0, 255],
    [255, 0, 170],
    [255, 0, 85],
  ]);

  const DEFAULT_POSE = Object.freeze({
    version: 1,
    skeleton: "coco18",
    joints: Object.freeze({
      nose: Object.freeze({ x: 0.50, y: 0.14 }),
      neck: Object.freeze({ x: 0.50, y: 0.24 }),
      right_shoulder: Object.freeze({ x: 0.41, y: 0.27 }),
      right_elbow: Object.freeze({ x: 0.35, y: 0.40 }),
      right_wrist: Object.freeze({ x: 0.31, y: 0.54 }),
      left_shoulder: Object.freeze({ x: 0.59, y: 0.27 }),
      left_elbow: Object.freeze({ x: 0.65, y: 0.40 }),
      left_wrist: Object.freeze({ x: 0.69, y: 0.54 }),
      right_hip: Object.freeze({ x: 0.45, y: 0.51 }),
      right_knee: Object.freeze({ x: 0.43, y: 0.70 }),
      right_ankle: Object.freeze({ x: 0.41, y: 0.90 }),
      left_hip: Object.freeze({ x: 0.55, y: 0.51 }),
      left_knee: Object.freeze({ x: 0.57, y: 0.70 }),
      left_ankle: Object.freeze({ x: 0.59, y: 0.90 }),
      right_eye: Object.freeze({ x: 0.48, y: 0.13 }),
      left_eye: Object.freeze({ x: 0.52, y: 0.13 }),
      right_ear: Object.freeze({ x: 0.46, y: 0.15 }),
      left_ear: Object.freeze({ x: 0.54, y: 0.15 }),
    }),
  });

  function clamp(value, minimum = 0, maximum = 1) {
    return Math.min(maximum, Math.max(minimum, value));
  }

  function clonePose(pose) {
    return {
      version: pose.version,
      skeleton: pose.skeleton,
      joints: Object.fromEntries(
        JOINT_NAMES.map((name) => [
          name,
          { x: pose.joints[name].x, y: pose.joints[name].y },
        ])
      ),
    };
  }

  function poseBounds(pose) {
    const points = Object.values(pose.joints);
    return {
      left: Math.min(...points.map((point) => point.x)),
      top: Math.min(...points.map((point) => point.y)),
      right: Math.max(...points.map((point) => point.x)),
      bottom: Math.max(...points.map((point) => point.y)),
    };
  }

  function translatePose(pose, dx, dy) {
    const bounds = poseBounds(pose);
    const safeDx = clamp(dx, -bounds.left, 1 - bounds.right);
    const safeDy = clamp(dy, -bounds.top, 1 - bounds.bottom);
    const translated = clonePose(pose);
    for (const point of Object.values(translated.joints)) {
      point.x += safeDx;
      point.y += safeDy;
    }
    return translated;
  }

  function maximumScale(pose, centerX, centerY) {
    let maximum = Infinity;
    for (const point of Object.values(pose.joints)) {
      const offsetX = point.x - centerX;
      const offsetY = point.y - centerY;
      if (offsetX > 0) maximum = Math.min(maximum, (1 - centerX) / offsetX);
      if (offsetX < 0) maximum = Math.min(maximum, (0 - centerX) / offsetX);
      if (offsetY > 0) maximum = Math.min(maximum, (1 - centerY) / offsetY);
      if (offsetY < 0) maximum = Math.min(maximum, (0 - centerY) / offsetY);
    }
    return maximum;
  }

  function scalePose(pose, factor) {
    const bounds = poseBounds(pose);
    const centerX = (bounds.left + bounds.right) / 2;
    const centerY = (bounds.top + bounds.bottom) / 2;
    const safeFactor = clamp(
      Number.isFinite(factor) ? factor : 1,
      0.05,
      maximumScale(pose, centerX, centerY)
    );
    const scaled = clonePose(pose);
    for (const point of Object.values(scaled.joints)) {
      point.x = centerX + (point.x - centerX) * safeFactor;
      point.y = centerY + (point.y - centerY) * safeFactor;
    }
    return scaled;
  }

  function oppositeName(name) {
    if (name.startsWith("left_")) return "right_" + name.slice(5);
    if (name.startsWith("right_")) return "left_" + name.slice(6);
    return name;
  }

  function mirrorPose(pose) {
    const bounds = poseBounds(pose);
    const centerX = (bounds.left + bounds.right) / 2;
    const mirrored = clonePose(pose);
    for (const name of JOINT_NAMES) {
      const source = pose.joints[oppositeName(name)];
      mirrored.joints[name] = {
        x: centerX * 2 - source.x,
        y: source.y,
      };
    }
    return mirrored;
  }

  function samePose(left, right) {
    return JOINT_NAMES.every(
      (name) =>
        left.joints[name].x === right.joints[name].x &&
        left.joints[name].y === right.joints[name].y
    );
  }

  class PoseHistory {
    constructor(initialPose, limit = 100) {
      this.limit = limit;
      this.current = clonePose(initialPose);
      this.undoStack = [];
      this.redoStack = [];
    }

    push(nextPose) {
      if (samePose(this.current, nextPose)) return clonePose(this.current);
      this.undoStack.push(clonePose(this.current));
      if (this.undoStack.length > this.limit) this.undoStack.shift();
      this.current = clonePose(nextPose);
      this.redoStack = [];
      return clonePose(this.current);
    }

    undo() {
      if (!this.undoStack.length) return null;
      this.redoStack.push(clonePose(this.current));
      this.current = this.undoStack.pop();
      return clonePose(this.current);
    }

    redo() {
      if (!this.redoStack.length) return null;
      this.undoStack.push(clonePose(this.current));
      this.current = this.redoStack.pop();
      return clonePose(this.current);
    }
  }

  function validDocument(document) {
    if (!document || document.version !== 1 || document.skeleton !== "coco18") {
      return false;
    }
    if (!document.joints) return false;
    const names = Object.keys(document.joints);
    if (
      names.length !== JOINT_NAMES.length ||
      !JOINT_NAMES.every((name) => names.includes(name))
    ) {
      return false;
    }
    return JOINT_NAMES.every((name) => {
      const point = document.joints[name];
      return (
        point &&
        Number.isFinite(point.x) &&
        Number.isFinite(point.y) &&
        point.x >= 0 &&
        point.x <= 1 &&
        point.y >= 0 &&
        point.y <= 1
      );
    });
  }

  class PoseEditor {
    constructor(canvas, options = {}) {
      if (!canvas || typeof canvas.getContext !== "function") {
        throw new TypeError("PoseEditor requires a canvas");
      }
      this.canvas = canvas;
      this.context = canvas.getContext("2d");
      this.onChange = options.onChange || function () {};
      this.history = new PoseHistory(DEFAULT_POSE);
      this.pose = clonePose(DEFAULT_POSE);
      this.mode = "joint";
      this.selectedJoint = null;
      this.activePointer = null;
      this.gestureStart = null;
      this.gestureOrigin = null;
      this.scaleBase = null;
      this.bindEvents();
      this.render();
      this.emitChange();
    }

    bindEvents() {
      this.canvas.addEventListener("pointerdown", (event) => this.pointerDown(event));
      this.canvas.addEventListener("pointermove", (event) => this.pointerMove(event));
      this.canvas.addEventListener("pointerup", (event) => this.pointerUp(event));
      this.canvas.addEventListener("pointercancel", (event) => this.pointerUp(event));
      this.canvas.addEventListener("keydown", (event) => this.keyDown(event));
    }

    emitChange() {
      this.onChange({
        document: this.getDocument(),
        selectedJoint: this.selectedJoint,
        canUndo: this.history.undoStack.length > 0,
        canRedo: this.history.redoStack.length > 0,
      });
    }

    getDocument() {
      return clonePose(this.pose);
    }

    loadDocument(document) {
      if (!validDocument(document)) throw new TypeError("Invalid COCO-18 pose");
      this.history = new PoseHistory(document);
      this.pose = clonePose(document);
      this.selectedJoint = null;
      this.scaleBase = null;
      this.render();
      this.emitChange();
    }

    setMode(mode) {
      if (!["joint", "person"].includes(mode)) {
        throw new TypeError("Unsupported pose editor mode");
      }
      this.mode = mode;
      if (mode === "person") this.selectedJoint = null;
      this.render();
      this.emitChange();
    }

    setOutputSize(width, height) {
      this.canvas.width = width;
      this.canvas.height = height;
      this.render();
    }

    commit(nextPose) {
      this.pose = this.history.push(nextPose);
      this.render();
      this.emitChange();
    }

    previewScale(percent) {
      if (!this.scaleBase) this.scaleBase = clonePose(this.pose);
      this.pose = scalePose(this.scaleBase, percent / 100);
      this.render();
      this.emitChange();
    }

    commitScale() {
      if (!this.scaleBase) return;
      const scaled = clonePose(this.pose);
      this.pose = clonePose(this.scaleBase);
      this.scaleBase = null;
      this.commit(scaled);
    }

    mirror() {
      this.commit(mirrorPose(this.pose));
    }

    reset() {
      this.commit(DEFAULT_POSE);
    }

    undo() {
      const pose = this.history.undo();
      if (!pose) return;
      this.pose = pose;
      this.render();
      this.emitChange();
    }

    redo() {
      const pose = this.history.redo();
      if (!pose) return;
      this.pose = pose;
      this.render();
      this.emitChange();
    }

    normalizedPoint(event) {
      const bounds = this.canvas.getBoundingClientRect();
      return {
        x: clamp((event.clientX - bounds.left) / bounds.width),
        y: clamp((event.clientY - bounds.top) / bounds.height),
      };
    }

    nearestJoint(event) {
      const bounds = this.canvas.getBoundingClientRect();
      let nearest = null;
      let nearestDistance = 14;
      for (const name of JOINT_NAMES) {
        const point = this.pose.joints[name];
        const dx = point.x * bounds.width - (event.clientX - bounds.left);
        const dy = point.y * bounds.height - (event.clientY - bounds.top);
        const distance = Math.hypot(dx, dy);
        if (distance <= nearestDistance) {
          nearest = name;
          nearestDistance = distance;
        }
      }
      return nearest;
    }

    pointerDown(event) {
      if (this.activePointer !== null) return;
      this.canvas.focus();
      if (this.mode === "joint") {
        const joint = this.nearestJoint(event);
        if (!joint) return;
        this.selectedJoint = joint;
      }
      this.activePointer = event.pointerId;
      this.gestureStart = clonePose(this.pose);
      this.gestureOrigin = this.normalizedPoint(event);
      this.canvas.setPointerCapture(event.pointerId);
      this.render();
      this.emitChange();
    }

    pointerMove(event) {
      if (event.pointerId !== this.activePointer) return;
      const point = this.normalizedPoint(event);
      if (this.mode === "joint") {
        this.pose = clonePose(this.gestureStart);
        this.pose.joints[this.selectedJoint] = point;
      } else {
        this.pose = translatePose(
          this.gestureStart,
          point.x - this.gestureOrigin.x,
          point.y - this.gestureOrigin.y
        );
      }
      this.render();
      this.emitChange();
    }

    pointerUp(event) {
      if (event.pointerId !== this.activePointer) return;
      if (this.canvas.hasPointerCapture(event.pointerId)) {
        this.canvas.releasePointerCapture(event.pointerId);
      }
      const next = clonePose(this.pose);
      this.pose = clonePose(this.gestureStart);
      this.activePointer = null;
      this.gestureStart = null;
      this.gestureOrigin = null;
      this.commit(next);
    }

    keyDown(event) {
      if (!this.selectedJoint || !event.key.startsWith("Arrow")) return;
      event.preventDefault();
      const amount = event.shiftKey ? 10 : 1;
      const dx =
        event.key === "ArrowLeft"
          ? -amount / this.canvas.width
          : event.key === "ArrowRight"
            ? amount / this.canvas.width
            : 0;
      const dy =
        event.key === "ArrowUp"
          ? -amount / this.canvas.height
          : event.key === "ArrowDown"
            ? amount / this.canvas.height
            : 0;
      const next = clonePose(this.pose);
      const point = next.joints[this.selectedJoint];
      point.x = clamp(point.x + dx);
      point.y = clamp(point.y + dy);
      this.commit(next);
    }

    render() {
      const context = this.context;
      const width = this.canvas.width;
      const height = this.canvas.height;
      const scale = Math.min(width, height) / 512;
      const lineWidth = Math.max(2, Math.round(4 * scale));
      const radius = Math.max(3, Math.round(4 * scale));
      context.fillStyle = "#000000";
      context.fillRect(0, 0, width, height);
      context.lineCap = "round";
      LIMBS.forEach(([start, end], index) => {
        const a = this.pose.joints[start];
        const b = this.pose.joints[end];
        context.strokeStyle = "rgb(" + COLORS[index].join(",") + ")";
        context.lineWidth = lineWidth;
        context.beginPath();
        context.moveTo(a.x * (width - 1), a.y * (height - 1));
        context.lineTo(b.x * (width - 1), b.y * (height - 1));
        context.stroke();
      });
      JOINT_NAMES.forEach((name, index) => {
        const point = this.pose.joints[name];
        const x = point.x * (width - 1);
        const y = point.y * (height - 1);
        context.fillStyle = "rgb(" + COLORS[index].join(",") + ")";
        context.beginPath();
        context.arc(x, y, radius, 0, Math.PI * 2);
        context.fill();
        if (name === this.selectedJoint) {
          context.strokeStyle = "#ffffff";
          context.lineWidth = Math.max(2, radius / 2);
          context.beginPath();
          context.arc(x, y, radius * 2, 0, Math.PI * 2);
          context.stroke();
        }
      });
    }
  }

  return {
    JOINT_NAMES,
    LIMBS,
    COLORS,
    DEFAULT_POSE,
    PoseEditor,
    PoseHistory,
    clonePose,
    mirrorPose,
    poseBounds,
    scalePose,
    translatePose,
    validDocument,
  };
});
