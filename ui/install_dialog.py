from PySide6.QtCore import QProcess
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QMessageBox,
)


class InstallDialog(QDialog):
    def __init__(self, env_manager, parent=None, mode="auto"):
        super().__init__(parent)
        self.env_manager = env_manager
        self.mode = mode

        self.setWindowTitle("Ultralytics 训练环境安装 / 修复")
        self.resize(960, 680)

        self.process = None
        self.steps = []
        self.current_step_index = -1
        self.finished_ok = False
        self.selected_install_target = "cpu"

        self._init_ui()
        self._build_steps()
        self._refresh_step_list()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        self.summary_label = QLabel("准备安装 Ultralytics 训练环境...")
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setMinimum(0)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        self.step_list = QListWidget()
        layout.addWidget(self.step_list, 2)

        self.log_edit = QTextEdit()
        self.log_edit.setReadOnly(True)
        layout.addWidget(self.log_edit, 5)

        btn_layout = QHBoxLayout()
        self.start_btn = QPushButton("开始安装 / 修复")
        self.close_btn = QPushButton("关闭")

        self.start_btn.clicked.connect(self.start_install)
        self.close_btn.clicked.connect(self.on_close_clicked)

        btn_layout.addStretch()
        btn_layout.addWidget(self.start_btn)
        btn_layout.addWidget(self.close_btn)
        layout.addLayout(btn_layout)

    def _append_log(self, text: str):
        if not text:
            return
        self.log_edit.moveCursor(QTextCursor.End)
        self.log_edit.insertPlainText(text)
        self.log_edit.moveCursor(QTextCursor.End)

    def _build_steps(self):
        env_info = self.env_manager.get_environment_status()
        pyexe = self.env_manager.get_python_executable()

        base_req = str(self.env_manager.get_requirements_path("requirements.txt"))
        cpu_req = str(self.env_manager.get_requirements_path("requirements-cpu.txt"))
        cu121_req = str(self.env_manager.get_requirements_path("requirements-gpu-cu121.txt"))
        cu118_req = str(self.env_manager.get_requirements_path("requirements-gpu-cu118.txt"))

        verify_gpu_code = (
            "import sys\n"
            "try:\n"
            "    import torch\n"
            "    import ultralytics\n"
            "    print('torch_version=', torch.__version__)\n"
            "    print('ultralytics_version=', ultralytics.__version__)\n"
            "    print('cuda_available=', torch.cuda.is_available())\n"
            "    print('cuda_device_count=', torch.cuda.device_count())\n"
            "    sys.exit(0 if torch.cuda.is_available() and torch.cuda.device_count() > 0 else 1)\n"
            "except Exception as e:\n"
            "    print('verify_error=', e)\n"
            "    sys.exit(1)\n"
        )

        verify_cpu_code = (
            "import sys\n"
            "try:\n"
            "    import torch\n"
            "    import ultralytics\n"
            "    print('torch_version=', torch.__version__)\n"
            "    print('ultralytics_version=', ultralytics.__version__)\n"
            "    print('cuda_available=', torch.cuda.is_available())\n"
            "    print('cuda_device_count=', torch.cuda.device_count())\n"
            "    sys.exit(0)\n"
            "except Exception as e:\n"
            "    print('verify_error=', e)\n"
            "    sys.exit(1)\n"
        )

        uninstall_cmd = [
            pyexe,
            "-m",
            "pip",
            "uninstall",
            "-y",
            "torch",
            "torchvision",
            "torchaudio",
        ]

        ultralytics_install_cmd = [
            pyexe,
            "-m",
            "pip",
            "install",
            "ultralytics",
            "-i",
            "https://pypi.tuna.tsinghua.edu.cn/simple",
        ]

        install_target = self.mode
        if install_target == "auto":
            install_target = env_info.get("recommended_install_target", "cpu")
        self.selected_install_target = install_target

        target_name_map = {
            "cpu": "CPU Ultralytics 训练环境",
            "cu118": "GPU Ultralytics 训练环境 cu118",
            "cu121": "GPU Ultralytics 训练环境 cu121",
        }

        req_map = {
            "cpu": cpu_req,
            "cu118": cu118_req,
            "cu121": cu121_req,
        }

        self.steps = [
            {
                "name": "升级 pip",
                "cmd": [pyexe, "-m", "pip", "install", "--upgrade", "pip"],
                "required": False,
                "kind": "normal",
                "status": "pending",
            },
            {
                "name": "安装基础界面依赖 requirements.txt",
                "cmd": [pyexe, "-m", "pip", "install", "-r", base_req],
                "required": True,
                "kind": "normal",
                "status": "pending",
            },
            {
                "name": "清理旧 torch / torchvision / torchaudio",
                "cmd": uninstall_cmd,
                "required": False,
                "kind": "normal",
                "status": "pending",
            },
            {
                "name": f"安装 {target_name_map.get(install_target, 'CPU Ultralytics 训练环境')}",
                "cmd": [pyexe, "-m", "pip", "install", "-r", req_map.get(install_target, cpu_req)],
                "required": True,
                "kind": "install_target",
                "status": "pending",
            },
            {
                "name": "安装 ultralytics",
                "cmd": ultralytics_install_cmd,
                "required": True,
                "kind": "install_ultralytics",
                "status": "pending",
            },
            {
                "name": "验证 Ultralytics 训练环境",
                "cmd": [pyexe, "-c", verify_cpu_code if install_target == "cpu" else verify_gpu_code],
                "required": True,
                "kind": "verify_target",
                "status": "pending",
            },
        ]

        reason = env_info.get("recommended_install_reason", "")
        nvidia_info = env_info.get("nvidia", {})
        gpu_name = nvidia_info.get("gpu_name") or "未检测到"
        driver_version = nvidia_info.get("driver_version") or "未知"
        supported_family = env_info.get("supported_family", "YOLOv8 / YOLOv5u / YOLO11")

        self.summary_label.setText(
            "将按自动判定逻辑安装 / 修复 Ultralytics 训练环境。\n\n"
            f"支持训练体系: {supported_family}\n"
            f"检测到显卡: {gpu_name}\n"
            f"驱动版本: {driver_version}\n"
            f"推荐安装目标: {install_target}\n"
            f"判定依据: {reason}"
        )

        self.progress_bar.setMaximum(len(self.steps))
        self.progress_bar.setValue(0)

    def _refresh_step_list(self):
        self.step_list.clear()
        icon_map = {
            "pending": "○",
            "running": "▶",
            "success": "✓",
            "failed": "✗",
            "skipped": "—",
        }
        for step in self.steps:
            prefix = icon_map.get(step["status"], "○")
            item = QListWidgetItem(f"{prefix} {step['name']}")
            self.step_list.addItem(item)

    def start_install(self):
        self.start_btn.setEnabled(False)
        self._append_log("开始安装 / 修复 Ultralytics 训练环境...\n\n")
        self._append_log(f"本次目标环境: {self.selected_install_target}\n")
        self._append_log("支持训练体系: YOLOv8 / YOLOv5u / YOLO11\n\n")
        self._run_next_step()

    def _run_next_step(self):
        self.current_step_index += 1

        if self.current_step_index >= len(self.steps):
            self.finished_ok = True
            self.progress_bar.setValue(len(self.steps))
            self._append_log("\nUltralytics 训练环境安装流程已完成。\n")
            QMessageBox.information(
                self,
                "安装完成",
                "Ultralytics 训练环境安装完成，请关闭软件并重新打开。"
            )
            return

        step = self.steps[self.current_step_index]

        if step["status"] in ("success", "skipped"):
            self._run_next_step()
            return

        step["status"] = "running"
        self._refresh_step_list()
        self.progress_bar.setValue(self.current_step_index)

        cmd = step["cmd"]
        self._append_log(f"\n{'=' * 70}\n")
        self._append_log(f"当前步骤：{step['name']}\n")
        self._append_log(f"命令：{' '.join(cmd)}\n")
        self._append_log(f"{'=' * 70}\n")

        self.process = QProcess(self)
        self.process.setProgram(cmd[0])
        self.process.setArguments(cmd[1:])
        self.process.setWorkingDirectory(str(self.env_manager.get_project_root()))
        self.process.setProcessChannelMode(QProcess.MergedChannels)

        self.process.readyReadStandardOutput.connect(self._on_ready_read)
        self.process.finished.connect(self._on_process_finished)

        self.process.start()

    def _on_ready_read(self):
        if self.process is None:
            return
        data = self.process.readAllStandardOutput().data()
        if not data:
            return
        text = data.decode("utf-8", errors="ignore")
        self._append_log(text)

    def _on_process_finished(self, exit_code, exit_status):
        step = self.steps[self.current_step_index]
        kind = step.get("kind", "normal")
        success = exit_code == 0

        if success:
            step["status"] = "success"
            if kind == "verify_target":
                self._append_log(f"\n{self.selected_install_target} Ultralytics 训练环境验证成功。\n")
            self._refresh_step_list()
            self._run_next_step()
            return

        step["status"] = "failed"
        self._refresh_step_list()

        if kind == "verify_target":
            QMessageBox.critical(
                self,
                "安装失败",
                f"{self.selected_install_target} Ultralytics 训练环境已安装，但验证失败，请查看日志。"
            )
            self.start_btn.setEnabled(True)
            return

        if step.get("required", True):
            QMessageBox.critical(self, "安装失败", f"步骤失败：{step['name']}\n请查看日志。")
            self.start_btn.setEnabled(True)
            return

        self._run_next_step()

    def _kill_running_process(self):
        if self.process is None:
            return
        if self.process.state() != QProcess.NotRunning:
            self.process.kill()
            self.process.waitForFinished(3000)

    def on_close_clicked(self):
        if self.process is not None and self.process.state() != QProcess.NotRunning:
            reply = QMessageBox.question(
                self,
                "确认关闭",
                "安装仍在进行中，确定要关闭吗？关闭后本次安装会被中断。",
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return
            self._kill_running_process()

        self.close()

    def closeEvent(self, event):
        if self.process is not None and self.process.state() != QProcess.NotRunning:
            reply = QMessageBox.question(
                self,
                "确认关闭",
                "安装仍在进行中，确定要关闭吗？关闭后本次安装会被中断。",
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                event.ignore()
                return
            self._kill_running_process()

        event.accept()