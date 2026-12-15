# 环境准备（macOS + AutoDL）

这篇讲清楚三件事：环境方案怎么选、虚拟环境怎么搭、搭好以后怎么用。

> [!TIP]
> **一句话结论：本地用虚拟环境，训练上云端。**
> - 在项目里：用项目自己的 `.venv`
> - 在其他地方：用一套共用环境 `~/.venvs/ai`
> - `cd` 时自动切换，打开终端就能直接 `python xxx.py`
> - 需要显卡长时间训练：租 AutoDL 的云服务器

## 🧭 1. 方案对比

### 1.1 代码在哪里跑

| 方案 | 做法 | 优点 | 缺点 | 适合 |
| --- | --- | --- | --- | --- |
| **本地全局环境** | 直接用系统或 Homebrew 的 Python 装包 | 不用任何配置 | 所有项目共用一套包，版本容易冲突<br>系统自带的 Python 只有 3.9<br>Homebrew 的 Python 不允许直接 `pip install`<br>装乱了很难还原 | ❌ 不推荐 |
| **本地虚拟环境** | 每个项目一个独立的环境目录 | 项目之间互不影响<br>坏了删掉重建就行 | 用之前要先激活（2.5 用自动切换解决）<br>每个环境单独装包，占磁盘 | ✅ 学习、写代码、小规模实验 |
| **云端 GPU（AutoDL）** | 按小时租带 NVIDIA 显卡的服务器 | 有 CUDA，显存大<br>镜像预装了 PyTorch 和 CUDA | 要花钱，开着机就一直计费<br>代码和数据要传上去，依赖要重新装 | ✅ 大模型、长时间训练 |

> [!NOTE]
> Mac 的 Apple 芯片可以用 MPS 给 PyTorch 加速，调试代码、跑小模型够用。但它没有 CUDA，很多训练代码和库只支持 CUDA，这时就要上云端。Colab、Kaggle 也提供免费 GPU，但有使用时长限制，国内访问也不方便。

### 1.2 虚拟环境用什么工具

| 工具 | 是什么 | 优点 | 缺点 |
| --- | --- | --- | --- |
| **venv** | Python 自带的模块 | 不用额外安装<br>最标准，编辑器和各种工具都认 | 只能用本机已经装好的 Python 版本<br>装包速度一般 |
| **uv**<br>⭐ 本仓库选用 | 新一代 Python 包管理工具 | 装包比 pip 快很多<br>能自己下载指定版本的 Python<br>建出来的就是标准 venv | 需要单独安装<br>部分命令和 pip 不一样 |
| **conda**<br>（Anaconda / Miniconda） | 数据科学领域常用的环境管理工具 | 能装 Python 以外的依赖（CUDA 工具包、C/C++ 库）<br>很多论文项目提供 `environment.yml` | Anaconda 完整安装要占几个 GB<br>和 pip 混用容易出问题<br>Anaconda 官方源对大机构商用收费 |

### 1.3 本仓库的选择

![本仓库的环境方案：本地 Mac 上项目目录用项目自己的 .venv、其他目录用共用环境 ~/.venvs/ai；代码和 requirements.txt 推到 GitHub，AutoDL 上 git clone 后安装依赖、后台训练](assets/env-overview.svg)

- **本地用 uv 建标准 venv**：系统自带的 Python 只有 3.9，uv 可以直接下载 3.12 并创建环境。日常还是用熟悉的 `python` 和 `pip`。
- **两层环境**：项目里用项目自己的 `.venv`，依赖记在 `requirements.txt`；随手练习、跑小脚本用共用环境 `~/.venvs/ai`。
- **自动切换**：每次 `cd` 时，zsh 自动激活对应的环境，不用手动 `source activate`。
- **训练上 AutoDL**：本地跑通后把代码推到 GitHub，在服务器上用镜像自带的 PyTorch 训练。
- **暂不用 conda**：目前用到的包 pip 都能装。遇到只提供 `environment.yml` 的项目，处理方法见 3.2。

## 🛠️ 2. 构建虚拟环境（只做一次）

一共 6 步，做完以后打开终端就能直接运行 Python。

### 2.1 安装工具

```bash
xcode-select --install                                   # 编译器和 git
# Homebrew：执行 brew.sh 首页上的那行命令
brew install uv
brew install --cask visual-studio-code
code --install-extension ms-python.python --install-extension ms-toolsai.jupyter
```

### 2.2 配置国内镜像

pip 和 uv 各配一份，都用清华源：

```bash
mkdir -p ~/.config/pip ~/.config/uv
cat > ~/.config/pip/pip.conf <<'EOF'
[global]
index-url = https://pypi.tuna.tsinghua.edu.cn/simple
EOF
cat > ~/.config/uv/uv.toml <<'EOF'
[[index]]
url = "https://pypi.tuna.tsinghua.edu.cn/simple"
default = true
EOF
```

### 2.3 创建共用环境

```bash
uv venv ~/.venvs/ai --python 3.12 --seed   # 本机没有 3.12 时 uv 会自动下载
source ~/.venvs/ai/bin/activate
pip install numpy pandas matplotlib torch ipykernel
```

`ipykernel` 是在 VS Code 里运行 notebook 用的。

> [!WARNING]
> 一定要加 `--seed`，它会在环境里装上 pip。不加的话环境里没有 pip，`pip install` 会把包装到别的 Python 里去。

### 2.4 创建项目环境

在项目根目录执行，以本仓库为例：

```bash
cd ~/Desktop/AI/AI-Study
uv venv --python 3.12 --seed               # 在当前目录生成 .venv
source .venv/bin/activate
pip install numpy pandas matplotlib
pip freeze > requirements.txt              # 记录依赖，提交到 git
printf '.venv/\n__pycache__/\n.DS_Store\n' >> .gitignore
```

### 2.5 配置自动切换

把下面这段加到 `~/.zshrc` 末尾：

```zsh
# 自动切换 Python 环境：
#   项目中（当前目录或任一上级目录有 .venv）→ 用项目自己的 .venv
#   其他地方 → 用共用环境 ~/.venvs/ai
auto_venv() {
  local shared=~/.venvs/ai
  local target=$shared
  local dir=$PWD
  while [[ $dir != / ]]; do
    if [[ -f $dir/.venv/bin/activate ]]; then
      target=$dir/.venv
      break
    fi
    dir=${dir:h}
  done
  [[ $VIRTUAL_ENV == $target ]] && return
  (( $+functions[deactivate] )) && deactivate
  [[ -f $target/bin/activate ]] && source $target/bin/activate
}
autoload -U add-zsh-hook
add-zsh-hook chpwd auto_venv
auto_venv
```

每次 `cd` 时，它从当前目录开始逐级往上找 `.venv`，用找到的第一个；一直找到根目录都没有，就用共用环境。最后一行让新打开的终端也立即生效。

![cd 时自动切换 Python 环境：从当前目录逐级往上找 .venv，找到就激活项目环境，没找到就激活共用环境 ~/.venvs/ai](assets/auto-venv-flow.svg)

> [!WARNING]
> 不要在项目的子目录里再建 `.venv`，否则进入子目录时用的是子目录的环境，而不是项目的。

### 2.6 验证

新开一个终端，三条命令的输出和注释一致，就说明配置成功：

```bash
cd ~ && echo $VIRTUAL_ENV                       # 输出 …/.venvs/ai
cd ~/Desktop/AI/AI-Study && echo $VIRTUAL_ENV   # 输出 …/AI-Study/.venv
cd ~ && python -c "import torch; print(torch.backends.mps.is_available())"   # True 表示 torch 能用 Mac 的 GPU
```

## 🚀 3. 后续使用

### 3.1 日常

打开终端，`cd` 到哪里，环境就切到哪里，直接运行：

```bash
cd ~/Desktop/AI/AI-Study/01-ai-foundations/01-numpy-speedrun
python index.py
```

| 想做什么 | 怎么做 |
| --- | --- |
| 看当前用的哪个环境 | 提示符最前面的括号里是环境名，或者执行 `echo $VIRTUAL_ENV` |
| 在 Python 里确认环境 | 脚本或 Notebook 里运行 `import sys`，再看 `sys.executable`（解释器路径，应在 `.venv` 或 `~/.venvs/ai` 下）和 `sys.version`（版本）；`Path.cwd()` 看工作目录，相对路径从这里算起<br>脚本能导入的包 Notebook 导入不了：比较两边的 `sys.executable`，再在 Select Kernel 里换成同一个环境 |
| 给项目装包 | 在项目里执行 `pip install xxx`，装完执行 `pip freeze > requirements.txt` 更新记录 |
| 给共用环境装包 | 在项目外执行 `pip install xxx` |
| 装包嫌慢 | 把 `pip install` 换成 `uv pip install` |
| 新建项目环境 | 在项目根目录执行 `uv venv --python 3.12 --seed`，再执行 `cd .`，就会自动切换过去 |
| 在 VS Code 里用 | `code .` 打开项目，按 `Cmd+Shift+P` → Python: Select Interpreter → 选 `.venv`<br>打开 `.ipynb` 后，在右上角 Select Kernel 里选同一个环境 |

### 3.2 运行别人的项目

```bash
git clone <仓库地址> && cd <项目目录>
uv venv --python 3.10 --seed     # Python 版本按项目 README 选
cd .                             # 触发自动切换
pip install -r requirements.txt
python main.py
```

上面是项目提供 `requirements.txt` 的情况。提供的是别的文件时：

| 项目提供的文件 | 怎么装环境 |
| --- | --- |
| `pyproject.toml` + `uv.lock` | 用 `uv sync` 代替建环境和装包两步，它会在项目里建好 `.venv` 并装好依赖<br>`uv sync` 建的环境里没有 pip，所以这类项目装包要用 `uv add xxx` |
| 只有 `environment.yml` | 把 `dependencies` 下的包整理成 `requirements.txt`，再按上面处理 |

### 3.3 在 AutoDL 上训练

**① 本地**：依赖变了就导出一次，去掉 torch 系列（服务器用镜像自带的 CUDA 版）。

```bash
pip freeze | grep -vE '^(torch|torchvision|torchaudio)==' > requirements.txt
git add requirements.txt && git commit -m "更新 requirements.txt" && git push
```

**② 服务器**：选镜像时，Python 版本尽量和本地一致，否则 `requirements.txt` 里固定的版本可能装不上。然后直接用镜像自带的环境和 pip，不用再建虚拟环境。

```bash
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple   # 只做一次
source /etc/network_turbo                    # 学术加速，访问 GitHub 更快
cd /root/autodl-tmp                          # 数据盘，空间比系统盘大
git clone <仓库地址> && cd <项目目录>
pip install -r requirements.txt
nohup python -u train.py > train.log 2>&1 &  # 后台运行，关掉终端也不停
tail -f train.log                            # Ctrl + C 只退出查看，不影响训练
```

> [!WARNING]
> AutoDL 按开机时长计费，训练结束后记得在控制台关机。

### 3.4 出问题就重建

> [!TIP]
> 环境坏了不要修补，删掉重建最省事。依赖都记在 `requirements.txt` 里，重建只要两行命令。

```bash
rm -rf .venv && uv venv --python 3.12 --seed && cd .
pip install -r requirements.txt
```

清理缓存：`pip cache purge`、`uv cache prune`。
