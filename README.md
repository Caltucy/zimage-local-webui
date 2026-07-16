# Z-Image Local Web

面向 Windows 的本地 Z-Image 网页界面，通过
[`nihui/zimage-ncnn-vulkan`](https://github.com/nihui/zimage-ncnn-vulkan)
调用 ncnn Vulkan 推理。

本仓库只包含网页应用源码，不包含 ncnn 可执行文件、模型权重或生成图片。

## 功能

- 文生图：常用尺寸预设、自定义宽高、Seed、步数、负面提示词和 GPU 选择。
- 局部重绘：在浏览器 Canvas 上直接绘制、擦除、反选和撤销 Mask。
- 扩图：分别设置左、上、右、下扩展像素，并实时预估输出尺寸。
- 单 GPU FIFO 队列、SSE 实时进度和任务取消。
- SQLite 本地历史、结果预览、下载和删除。
- 共享密码登录，适合受信任的家庭或工作室局域网。

## 环境要求

- Windows 10 或 Windows 11
- Python 3.10 或更高版本
- 支持 Vulkan 的显卡及驱动
- `zimage-ncnn-vulkan` Windows 发行版和 Z-Image Turbo 模型

应用按下面的同级目录结构查找 ncnn。发行版目录名称必须保持为
`zimage-ncnn-vulkan-20260626-windows`：

```text
parent-directory/
|-- repository/
|   |-- app/
|   |-- static/
|   |-- setup.ps1
|   `-- start.ps1
`-- zimage-ncnn-vulkan/
    `-- zimage-ncnn-vulkan-20260626-windows/
        |-- zimage-ncnn-vulkan.exe
        `-- z-image-turbo/
```

请从上游项目的
[`Releases`](https://github.com/nihui/zimage-ncnn-vulkan/releases)
获取程序，并按上面的结构放置模型。

## 安装

在仓库根目录打开 PowerShell：

```powershell
.\setup.ps1
```

脚本会创建 `.venv` 并安装固定版本的运行依赖。

## 启动

```powershell
.\start.ps1
```

首次启动会要求设置至少 8 位共享密码。服务默认监听 `0.0.0.0:7860`：

- 本机访问：`http://127.0.0.1:7860`
- 局域网访问：使用启动日志显示的 LAN 地址

Windows 防火墙首次询问时，建议只允许专用网络。

## 尺寸与 Mask

文生图参数按宽度、高度顺序传给 ncnn：

```text
-s width,height
```

宽高范围为 256-2048，必须为 16 的倍数，总像素不超过 1,048,576。

扩图参数顺序为左、上、右、下：

```text
-x left,top,right,bottom
```

Mask 使用白色表示重绘、黑色表示保留。网页内部使用透明区域显示保留范围，导出时会转换为 ncnn 所需的黑白 Mask。

## 姿势控制

“姿势控制”页面提供单人 COCO-18 骨架编辑器。拖动关节点或整体移动、缩放、镜像骨架后，服务端会保存可编辑的 `pose.json`，并渲染与输出尺寸一致的 `control.png`，再调用 ncnn ControlNet。

ControlNet 模型目录必须和 `z-image-turbo` 同级：

```text
zimage-ncnn-vulkan-20260626-windows/
├── zimage-ncnn-vulkan.exe
├── z-image-turbo/
└── z-image-control/
    ├── z_image_control_refiner.ncnn.bin
    ├── z_image_control_refiner.ncnn.param
    ├── z_image_control_unified.ncnn.bin
    └── z_image_control_unified.ncnn.param
```

控制强度默认值为 `0.75`。姿势控制只约束身体结构和头部方向，不保证人物身份或人脸一致。

## 测试

安装开发依赖并运行测试：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
node --test tests_js/pose-editor.test.cjs
node --check static/pose-editor.js
node --check static/app.js
```

## 本地数据

密码哈希、SQLite 数据库、上传图片、Mask 和生成结果保存在 `data/`。
该目录已被 `.gitignore` 排除，不应提交到版本控制。

## 安全说明

共享密码只提供轻量级局域网访问保护。服务没有配置 HTTPS，不要直接暴露到公网，也不要在不受信任的网络中开放端口 7860。

## 上游项目

推理由 [`nihui/zimage-ncnn-vulkan`](https://github.com/nihui/zimage-ncnn-vulkan) 提供。ncnn 程序、Z-Image 模型及其权重不属于本仓库，请分别遵守对应上游项目和模型的许可证。

## License

本网页应用源码使用 [MIT License](LICENSE)。
