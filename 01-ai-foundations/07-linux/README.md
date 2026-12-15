# 07 · Linux 复习笔记

[01 · AI 基础](../README.md) ｜ 相关：[环境准备 · 在 AutoDL 上训练](../00-python-env/environment.md#33-在-autodl-上训练)

一句话：**Linux 里一切皆文件，靠命令行操作**。先会在目录里走动、增删改查文件，再学会用管道把 `grep`、`sort`、`awk` 这类小工具串起来处理文本；权限决定谁能读写执行，进程和网络命令用来盯住训练任务、连上远程服务器；最后会用 vim 改配置、写 shell 脚本把命令存下来重复用。在 AutoDL 上跑一次训练，这九章的内容基本都会用到。

> [!TIP]
> **复习方法：先回答下面目录里的问题，答不上来再点进那一章。**
> - 每章四块：命令速查 → 实际跑一遍 → 易错 → 🧪 读代码题（先预测输出，再点开答案）
> - 彩色框：**Note** 是读法，**Warning** 是易错（含课件勘误），**Tip** 是在服务器 / 训练里的用处
> - 命令都在 Ubuntu 22.04（bash 5.1、GNU coreutils 8.32）里实际运行过，`# →` 后面就是输出。macOS 自带的是 BSD 版本，部分参数不同，比如 `sed -i ''`、`du -d 1`
> - 整理自课程课件「Linux」（11 页）；课件里发现的问题统一记在[课件勘误](#errata)

<a id="toc"></a>

| # | 章节 | 复习时先回答 | 课件页码 |
| :-: | --- | --- | :-: |
| 1 | [🐧 Linux 概述与目录结构](#ch01) | 配置文件、日志、临时文件分别放在哪个目录？ | 1–2 |
| 2 | [📂 文件操作](#ch02) | 删软链接时写成 `rm -rf link/`，会删掉什么？ | 3–4、11 |
| 3 | [🔀 重定向与管道](#ch03) | `cmd > f 2>&1` 和 `cmd 2>&1 > f`，报错信息分别去了哪？ | 4 |
| 4 | [📝 文本处理](#ch04) | 统计每个名字出现几次，为什么 `uniq -c` 前面要先 `sort`？ | 4–5 |
| 5 | [🔐 权限管理](#ch05) | `chmod 755` 是什么权限？目录只有 `r` 没有 `x`，能 `cd` 进去吗？ | 6 |
| 6 | [⚙️ 进程与系统资源](#ch06) | `kill` 和 `kill -9` 有什么区别？训练进程退出码 137 说明什么？ | 7 |
| 7 | [🌐 网络与远程连接](#ch07) | `ssh` 和 `scp` 指定端口，参数为什么大小写不一样？ | 8 |
| 8 | [✏️ Vim 编辑器](#ch08) | `:%s/old/new/` 不加 `g`，一行里有两个 `old` 会换几个？ | 8–9 |
| 9 | [🐚 Shell 脚本基础](#ch09) | 用 `sh run.sh` 运行带 `for ((i=1; ...))` 的脚本，为什么报错？ | 9–11 |

---

<a id="ch01"></a>

## 🐧 1. Linux 概述与目录结构

> [!NOTE]
> **读法**：Linux 只有一个根目录 `/`，硬盘、U 盘都「挂」在这棵树的某个位置下面；设备、进程信息也都表现为文件（`/dev`、`/proc`）。所以几乎所有操作都可以归结为：找到文件 → 读它 / 改它 / 运行它。

| 维度 | Linux | Windows |
| --- | --- | --- |
| 操作方式 | 命令行为主，GUI 为辅 | GUI 为主 |
| 文件系统 | 一切皆文件，单根 `/` | 多盘符 `C:\` `D:\` |
| 权限模型 | 用户 / 组 / 其他，rwx 三元组（[第 5 章](#ch05)） | ACL，继承式权限 |
| 包管理 | `apt` / `yum` / `pacman` | exe / msi / 应用商店 |
| 服务管理 | systemd / init | 服务管理器 |
| 路径分隔符 | `/` | `\` |
| 大小写 | 敏感：`Data.csv` 和 `data.csv` 是两个文件 | 不敏感 |

### 目录结构

| 目录 | 放什么 | 类比 |
| --- | --- | --- |
| `/home` | 普通用户主目录，`~` 就是 `/home/用户名` | `C:\Users` |
| `/root` | root 用户的主目录（AutoDL 登录后就在这） | 管理员专属 |
| `/etc` | 系统和软件的**配置文件** | 注册表 + 各种 ini |
| `/var` | **日志**（`/var/log`）、缓存等经常变的数据 | 日志目录 |
| `/tmp` | **临时文件**，重启可能被清空 | `%TEMP%` |
| `/usr` | 用户程序和库，`/usr/bin` 是大部分命令 | `C:\Program Files` |
| `/bin` / `/sbin` | 常用命令 / 系统管理命令 | 系统工具箱 |
| `/lib` / `/lib64` | 动态链接库 | `.dll` |
| `/opt` | 第三方软件的安装目录 | 自定义安装 |
| `/dev` | 设备文件（硬盘、终端、GPU） | 设备管理器 |
| `/proc` | 进程和内核信息的虚拟文件系统 | 任务管理器的数据源 |
| `/mnt` / `/media` | 临时挂载点（U 盘、光驱） | 挂载盘符 |
| `/boot` | 启动用的内核文件 | 启动分区 |
| `/run` | 运行时的临时状态 | 运行时状态 |

### APT 包管理（Debian / Ubuntu）

```bash
sudo apt update              # 更新软件源列表（装东西之前先做）
sudo apt install <包名>      # 安装，加 -y 跳过确认
sudo apt remove <包名>       # 卸载，保留配置文件
sudo apt purge <包名>        # 卸载，连配置一起删
sudo apt autoremove          # 清理不再需要的依赖
sudo apt upgrade             # 升级所有已安装的包
apt search <关键词>          # 搜索
apt show <包名>              # 查看详情
```

> [!WARNING]
> **易错**：`apt install` 报「Unable to locate package」，多半是没先 `apt update`。`apt` 装的是系统软件，Python 包还是用 `pip` 装，两者不要混。

> [!TIP]
> **在服务器上**：新版 Ubuntu 里 `/bin`、`/sbin`、`/lib` 其实都是指向 `/usr` 下面的软链接（[第 2 章](#ch02)）：
>
> ```bash
> ls -ld /bin /sbin /lib
> # → lrwxrwxrwx /bin -> usr/bin
> # → lrwxrwxrwx /sbin -> usr/sbin
> # → lrwxrwxrwx /lib -> usr/lib
> ```
>
> AutoDL 上系统盘小，数据和模型放 `/root/autodl-tmp`（数据盘），见[环境准备](../00-python-env/environment.md#33-在-autodl-上训练)。

🧪 **读代码题**：下面三样东西，分别最可能在哪个目录下找到？

```text
A. nginx 的配置文件 nginx.conf
B. 系统日志 syslog
C. 当前用户的 .bashrc
```

<details><summary>💡 看答案</summary>

A 在 `/etc/nginx/`，B 在 `/var/log/`，C 在 `~`（即 `/home/用户名/`，root 用户是 `/root/`）。

</details>

[↑ 回目录](#toc)

---

<a id="ch02"></a>

## 📂 2. 文件操作

### 导航与查看

| 命令 | 作用 |
| --- | --- |
| `pwd` | 显示当前目录的绝对路径 |
| `cd /path` | 切换目录；`cd` 回家目录 `~`，`cd ..` 回上一级，`cd -` 回**上一次所在**的目录 |
| `ls` / `ls -l` / `ls -a` / `ls -h` | 列出内容 / 详细信息 / 包含隐藏文件（`.` 开头）/ 大小用 K、M、G 显示，常组合成 `ls -lh`、`ls -la` |
| `ll` | Ubuntu 里是 `ls -alF` 的别名（定义在 `~/.bashrc`） |
| `history` | 查看历史命令 |

```bash
cd /tmp/p/q
cd /etc
cd -        # → /tmp/p/q（cd - 会顺便把目录打印出来）
cd ..
pwd         # → /tmp/p
```

### 创建、删除、复制、移动

| 命令 | 作用 |
| --- | --- |
| `mkdir dir` / `mkdir -p a/b/c` | 建目录 / 一次建多级，已存在也不报错 |
| `touch file` | 新建空文件；文件已存在就只更新修改时间 |
| `rmdir dir` | 删**空**目录 |
| `rm file` / `rm -r dir` / `rm -rf dir` | 删文件 / 递归删目录 / 强制递归删，不提示（**删了找不回**） |
| `cp src dest` / `cp -r` / `cp -p` | 复制文件 / 复制目录 / 保留权限和时间 |
| `mv old new` | 目标不存在就是改名，目标是已有目录就是移进去 |

### 查找

```bash
find /path -name "*.py"        # 按名字找，通配符要加引号
find . -type f -size +100M     # 只找文件（-type d 找目录），大于 100M
find . -mtime -7               # 最近 7 天内修改过
```

### 软链接（符号链接 ≈ Windows 快捷方式）

```bash
ln -s /real/path link          # 创建：先写真实路径，再写链接名
rm link                        # 删链接本身，不影响真实目录
cd -P link                     # 进入链接指向的真实目录
```

> [!WARNING]
> **易错**：删软链接**不要加 `/`**。`link/` 表示「链接指向的那个目录」：`rm link/` 会报错；`rm -rf link/` 不会报错，但会**清空真实目录里的文件**，链接本身反而还在：
>
> ```bash
> mkdir real && touch real/f1 real/f2 && ln -s real link
> rm link/      # → rm: cannot remove 'link/': Is a directory
> rm -rf link/  # 没有任何输出
> ls real       # → （空了，f1 f2 被删）
> ls -l link    # → lrwxrwxrwx ... link -> real（链接还在）
> ```

### 终端快捷键（课件第 11 页）

| 快捷键 | 功能 |
| --- | --- |
| `Tab` | 补全命令和路径，按两下列出所有候选 |
| `Ctrl+C` | 终止当前命令 |
| `Ctrl+R` | 反向搜索历史命令 |
| `Ctrl+A` / `Ctrl+E` | 光标移到行首 / 行尾 |
| `Ctrl+L` | 清屏（= `clear`） |
| `!!` | 重复上一条命令，常用 `sudo !!` |

> [!TIP]
> **在服务器上**：`find . -name "*.pt" -size +1G` 可以快速找出占空间的模型权重；`ln -s /root/autodl-tmp/data data` 把数据盘上的数据集链接到项目目录，代码里照常写 `data/`。

🧪 **读代码题**：在空目录里执行下面的命令，最后两条输出什么？

```bash
mkdir -p a/b
touch a/b/x.txt
cp -r a a2
mv a2 a3
ls
find . -name "*.txt"
```

<details><summary>💡 看答案</summary>

```text
a  a3
./a/b/x.txt
./a3/b/x.txt
```

`cp -r` 把整个 `a` 连同子目录复制成 `a2`，`mv` 再把 `a2` 改名为 `a3`（`a3` 原本不存在，所以是改名而不是移进去）。`find` 输出的顺序不一定固定。

</details>

[↑ 回目录](#toc)

---

<a id="ch03"></a>

## 🔀 3. 重定向与管道

> [!NOTE]
> **读法**：每个命令都有三个「口」：标准输入 stdin（0）、标准输出 stdout（1）、标准错误 stderr（2）。重定向就是把这些口接到文件上，管道 `|` 是把前一个命令的 stdout 接到后一个命令的 stdin。

| 写法 | 作用 |
| --- | --- |
| `cmd > file` | stdout 覆盖写入文件 |
| `cmd >> file` | stdout 追加到文件末尾 |
| `cmd 2> err.log` | 只把 stderr 写入文件 |
| `cmd > file 2>&1` | stdout 和 stderr 都写入文件 |
| `cmd &> file` | 同上，bash 的简写 |
| `cmd 2>/dev/null` | 丢掉报错信息 |
| `cmd1 \| cmd2` | 管道：cmd1 的输出作为 cmd2 的输入，例如 `cat file \| wc -l` |

```bash
echo a > f
echo b > f     # 覆盖，a 没了
echo c >> f    # 追加
cat f
# → b
# → c
```

> [!WARNING]
> **易错**：`2>&1` 的意思是「让 2 号口指向 1 号口**现在**指向的地方」，所以顺序有影响：
>
> ```bash
> ls /tmp/f /nope > out.txt 2>&1   # 先把 1 接到文件，再让 2 跟着 1 → 两条都进文件
> ls /tmp/f /nope 2>&1 > out.txt   # 先让 2 跟着 1（此时 1 还是屏幕），再把 1 接到文件
> # 屏幕 → ls: cannot access '/nope': No such file or directory
> # 文件 → /tmp/f
> ```
>
> 管道 `|` 只传 stdout，报错不会进管道。

> [!TIP]
> **在训练里**：`nohup python -u train.py > train.log 2>&1 &` 就是这一章的组合：stdout 和 stderr 都写进 `train.log`，程序报错的 traceback 也能在日志里看到；`-u` 让 Python 不缓冲输出，日志能实时刷新。

🧪 **读代码题**：执行后 `log` 文件里有几行？

```bash
echo start > log
ls /nope >> log
ls /nope >> log 2>&1
echo end >> log
```

<details><summary>💡 看答案</summary>

**3 行**：`start`、一条 `ls: cannot access '/nope': ...`、`end`。第二行的 `ls` 只重定向了 stdout，报错打印在屏幕上，没进文件；第三行加了 `2>&1`，报错才追加进去。

</details>

[↑ 回目录](#toc)

---

<a id="ch04"></a>

## 📝 4. 文本处理

### 查看文件

| 命令 | 作用 |
| --- | --- |
| `cat file` / `cat -n file` | 输出全部内容 / 带行号，适合小文件 |
| `head -n 20 file` / `tail -n 20 file` | 前 20 行 / 后 20 行 |
| `tail -f file` | 实时追踪文件末尾，看日志用，`Ctrl+C` 退出 |
| `less file` | 分页浏览，`/` 搜索，`q` 退出，适合大文件 |
| `wc -l file` | 统计行数 |

### 搜索、截取、排序、去重

| 命令 | 作用 |
| --- | --- |
| `grep "pat" file` | 输出包含 `pat` 的行 |
| `grep -r` / `-n` / `-i` / `-c` / `-v` / `-E` | 递归搜目录 / 显示行号 / 忽略大小写 / 只输出行数 / 反选 / 扩展正则（= `egrep`） |
| `cut -d: -f1,3 file` | 以 `:` 分隔，取第 1、3 列 |
| `sort` / `sort -n` / `sort -r` | 按字符排序 / 按数值排序 / 倒序 |
| `sort -t: -k3 -n file` | 以 `:` 分隔，按第 3 列数值排序 |
| `uniq` / `uniq -c` | 去掉**相邻**的重复行 / 顺便计数 |

### sed 与 awk

| 命令 | 作用 |
| --- | --- |
| `sed 's/old/new/g' file` | 每行所有 `old` 换成 `new`，结果打印到屏幕，**不改原文件** |
| `sed -i 's/old/new/g' file` | 直接改原文件（macOS 写 `sed -i '' ...`） |
| `sed -n '5,10p' file` | 只打印第 5–10 行 |
| `awk '{print $1, $3}' file` | 按空白分列，打印第 1、3 列 |
| `awk -F: '{print $1}' file` | 指定 `:` 为分隔符 |
| `awk '$3 > 100' file` | 只输出第 3 列大于 100 的行 |

用一个成绩文件跑一遍：

```bash
cat scores.txt
# alice:math:90
# bob:math:72
# alice:eng:85
# carol:math:72
# bob:eng:60

cut -d: -f1 scores.txt | sort | uniq -c   # 每个人出现几次
# →       2 alice
# →       2 bob
# →       1 carol
sort -t: -k3 -n scores.txt | head -1      # 分数最低的一行
# → bob:eng:60
awk -F: '$3 >= 80 {print $1}' scores.txt # 80 分以上的人
# → alice
# → alice
grep -c math scores.txt                   # → 3
grep -vc math scores.txt                  # → 2
sed -n '2,3p' scores.txt
# → bob:math:72
# → alice:eng:85
```

> [!WARNING]
> **易错**：
> - `uniq` 只合并**相邻**的重复行，不先 `sort` 会漏：`cut -d: -f1 scores.txt | uniq -c` 输出 5 行，每行都是 1。
> - `sort` 默认按字符比较：`10 9 100` 排成 `10 100 9`；数值要加 `-n`，排成 `9 10 100`。
> - `-k3` 表示「从第 3 列一直到行尾」当排序键，只想按第 3 列排写 `-k3,3n` 更严谨。
> - `sed` 不加 `-i` 不会改文件；加 `-i` 前先不带 `-i` 跑一次看看结果对不对。

> [!TIP]
> **在训练里**：日志一般一行一个 epoch，用这几个命令就能快速看结果：
>
> ```bash
> grep "^epoch" train.log | tail -n 1                               # 最新一轮
> # → epoch 4 loss 1.45 acc 0.51
> grep "^epoch" train.log | awk '{print $4, $2}' | sort -n | head -1  # loss 最低的是哪一轮
> # → 1.45 4
> grep -n -i warning train.log                                      # 找警告，带行号
> # → 3:WARNING lr too high
> ```

🧪 **读代码题**：用上面的 `scores.txt`，输出什么？

```bash
cut -d: -f2 scores.txt | sort | uniq -c | sort -rn | head -1
```

<details><summary>💡 看答案</summary>

```text
      3 math
```

先取第 2 列（科目），排序后计数得到 `3 math`、`2 eng`，再按数字倒序取第一行，也就是「出现最多的科目」。`sort | uniq -c | sort -rn` 是统计频次的固定套路。

</details>

[↑ 回目录](#toc)

---

<a id="ch05"></a>

## 🔐 5. 权限管理

### 读懂 `ls -l`

```text
-rwxr-xr--  1  user  group  1234  Jan 1 00:00  file.txt
│└┬┘└┬┘└┬┘
│ U  G  O        U = 所有者 user，G = 所属组 group，O = 其他人 others
└ 类型：- 文件，d 目录，l 软链接
```

| 字母 | 对文件 | 对目录 | 数字 |
| :-: | --- | --- | :-: |
| `r` | 能读内容 | 能 `ls` 列出文件名 | 4 |
| `w` | 能改内容 | 能在里面新建、删除、改名文件 | 2 |
| `x` | 能当程序运行 | 能 `cd` 进去、访问里面的文件 | 1 |

每组三个数字相加：`7`=rwx，`6`=rw-，`5`=r-x，`4`=r--，`0`=---。常用的有 `755`（自己全权，别人读和执行，用于目录、脚本）、`644`（自己读写，别人只读，用于普通文件）、`600`（只有自己能读写，用于 ssh 私钥）。

### 修改权限和归属

```bash
chmod u+x file               # 给所有者加执行权限（u/g/o/a，+/-/=）
chmod 755 file               # 数字法
chmod -R 755 dir/            # 递归修改整个目录
chown user file              # 改所有者
chown user:group file        # 同时改所有者和组
chown -R user:group dir/     # 递归修改
chgrp group file             # 只改组
```

```bash
chmod 640 run.sh; ls -l run.sh | cut -c1-10   # → -rw-r-----
./run.sh                                      # → bash: ./run.sh: Permission denied
bash run.sh                                   # → hi（交给 bash 读，只要 r 权限）
chmod u+x,o+r run.sh; stat -c '%a %A' run.sh  # → 744 -rwxr--r--
./run.sh                                      # → hi
```

> [!WARNING]
> **易错**：
> - 目录的 `r` 和 `x` 是分开的：只有 `r` 能看到文件名，但 `cd` 不进去、也读不了里面的文件；只有 `x` 能 `cd` 进去、能读已知名字的文件，但 `ls` 报 Permission denied。
> - 遇到权限问题别直接 `chmod -R 777`：所有人都能改、能删，是安全隐患，缺什么权限补什么。
> - root 不受读写权限限制，在 AutoDL 上用 root 时很少遇到这类报错，换普通用户才会碰到。

> [!TIP]
> **在服务器上**：写好启动脚本 `run.sh` 后 `chmod +x run.sh`，之后就能直接 `./run.sh`；本地的 ssh 私钥权限必须是 `600`，权限太宽 ssh 会拒绝使用。

🧪 **读代码题**：目录 `d` 的权限是 `744`，里面有文件 `f`。用**其他人**（非所有者、非同组）的身份执行，三条命令哪条能成功？

```bash
ls d
cat d/f
cd d
```

<details><summary>💡 看答案</summary>

只有 `ls d` 成功（输出 `f`）。其他人的权限是 `4` = `r--`：有 `r` 能列出文件名；没有 `x`，`cat d/f` 和 `cd d` 都是 `Permission denied`。

</details>

[↑ 回目录](#toc)

---

<a id="ch06"></a>

## ⚙️ 6. 进程与系统资源

### 进程

| 命令 | 作用 |
| --- | --- |
| `ps aux` | 查看所有进程的 PID、CPU、内存、状态 STAT |
| `ps aux \| grep train` | 找某个进程 |
| `pgrep -a train` | 同上，结果里不会混进 grep 自己 |
| `top` / `top -d 1` / `top -p PID` | 实时监控 / 每 1 秒刷新 / 只看某个进程；按 `P` 按 CPU 排、`M` 按内存排、`k` 杀进程、`q` 退出 |
| `kill PID` | 发 SIGTERM（15），请进程自己退出，程序可以先保存再退 |
| `kill -9 PID` | 发 SIGKILL（9），强制立刻结束，程序来不及做任何事 |
| `cmd &` / `jobs` / `fg` | 放到后台运行 / 看后台任务 / 拿回前台 |
| `nohup cmd &` | 后台运行，关掉终端也不停 |

`ps` 输出的 STAT 列：`R` 运行、`S` 睡眠、`T` 停止、`Z` 僵尸（已结束但父进程没回收）、`D` 不可中断睡眠（通常在等磁盘 IO）。

进程被信号杀掉时，退出码 = 128 + 信号编号：

```bash
sleep 100 & pid=$!           # $! 是刚放到后台的进程的 PID
kill $pid; wait $pid; echo $?     # → 143（128 + 15）
sleep 100 & pid=$!
kill -9 $pid; wait $pid; echo $?  # → 137（128 + 9）
```

### 磁盘、内存与服务

| 命令 | 作用 |
| --- | --- |
| `df -h` | 每块磁盘（分区）用了多少、还剩多少 |
| `du -sh dir/` | 某个目录总共占多大 |
| `du -h --max-depth=1 dir/` | 目录下每个子项各占多大（macOS 写 `du -h -d 1`） |
| `free -m` / `free -h` | 内存使用情况 |
| `hostname` | 主机名 |
| `systemctl start / stop / restart / status <服务>` | 启动 / 停止 / 重启 / 查看服务（systemd） |

> [!WARNING]
> **易错**：
> - `ps aux | grep sleep` 的结果里总会多一行 `grep sleep` 本身，别把它当成目标进程去 kill，用 `pgrep` 就没有这个问题。
> - 先用 `kill`，等几秒杀不掉再 `kill -9`：`-9` 不给程序保存 checkpoint、清理临时文件的机会。
> - `df` 看的是**整块盘**还剩多少，`du` 看的是**某个目录**占了多少。
> - AutoDL、Docker 容器里通常没有 systemd，`systemctl` 用不了。

> [!TIP]
> **在训练里**：
> - 看 GPU：`nvidia-smi`，持续刷新用 `watch -n 1 nvidia-smi`。
> - 训练突然退出、退出码 137、日志里只有 `Killed`：多半是**内存不够**被系统杀掉了（OOM Killer 发的就是 SIGKILL），减小 batch size 或 DataLoader 的 `num_workers`。
> - 磁盘写满会导致保存 checkpoint 失败，开训练前先 `df -h` 看一眼数据盘。

🧪 **读代码题**：下面两行分别输出什么？

```bash
sleep 100 & kill %1; wait %1; echo $?
python train.py; echo $?     # 假设训练中途被系统因内存不足杀掉
```

<details><summary>💡 看答案</summary>

- 第一行：`143`。`%1` 指 1 号后台任务，`kill` 默认发 SIGTERM（15），128 + 15 = 143。注意 `wait` 要带上 `%1` 或 PID，不带参数的 `wait` 总是返回 0。
- 第二行：`137`，OOM Killer 发的是 SIGKILL（9），128 + 9 = 137。

</details>

[↑ 回目录](#toc)

---

<a id="ch07"></a>

## 🌐 7. 网络与远程连接

| 命令 | 作用 |
| --- | --- |
| `ip addr` / `ifconfig` | 查看网卡和 IP；`ifconfig` 要装 net-tools，新系统默认没有 |
| `ping -c 4 www.baidu.com` | 测试能不能连通，`-c` 限制次数（不加会一直发，`Ctrl+C` 停） |
| `curl -O URL` / `curl -o 名字 URL` | 下载，保存为原文件名 / 指定名字 |
| `wget URL` | 下载 |
| `ss -tlnp` / `netstat -tlnp` | 列出正在监听的 TCP 端口和对应进程；`netstat` 同样要装 net-tools |
| `ss -tlnp \| grep :8888` | 看 8888 端口被谁占了 |
| `ssh user@host` / `ssh -p 2222 user@host` | 远程登录 / 指定端口 |
| `scp file user@host:/path` | 上传到远程 |
| `scp user@host:/path file` | 从远程下载 |
| `scp -r dir/ user@host:/path` | 复制整个目录 |

> [!NOTE]
> **读法**：`scp` 和 `cp` 一样是「从哪 → 到哪」，带 `user@host:` 的一边是远程。上传还是下载，只看远程写在前面还是后面。

> [!WARNING]
> **易错**：指定端口时，`ssh` 用小写 `-p`，`scp` 用**大写** `-P`（`scp` 的小写 `-p` 是「保留时间和权限」，和 `cp -p` 一样）。

> [!TIP]
> **在 AutoDL 上**：控制台给的登录命令形如 `ssh -p 12345 root@region-x.autodl.com`。大文件上传用 `scp` 或网盘；Jupyter / TensorBoard 端口被占用时，用 `ss -tlnp` 看是哪个进程。

🧪 **读代码题**：AutoDL 登录命令是 `ssh -p 12345 root@region-x.autodl.com`，想把服务器上的 `/root/autodl-tmp/out/best.pt` 下载到本地当前目录，命令怎么写？

<details><summary>💡 看答案</summary>

```bash
scp -P 12345 root@region-x.autodl.com:/root/autodl-tmp/out/best.pt .
```

端口用大写 `-P`；远程在前、本地 `.` 在后，所以是下载。

</details>

[↑ 回目录](#toc)

---

<a id="ch08"></a>

## ✏️ 8. Vim 编辑器

### 三种模式

```text
                 i / I / a / A / o / O
   一般模式  ─────────────────────────→  编辑模式（左下角显示 -- INSERT --）
  （打开时）  ←─────────────────────────
                         Esc
      │  ↑
 : / ?│  │Esc 或执行完命令
      ↓  │
   命令模式（底行输入 :wq、/关键词 等）
```

> [!NOTE]
> **读法**：不知道自己在哪个模式，就先按 `Esc`，一定会回到一般模式。一般模式下按键是「命令」而不是「输入字符」。

### 一般模式

| 按键 | 功能 |
| --- | --- |
| `i` / `a` | 在光标前 / 后插入 |
| `I` / `A` | 在行首 / 行尾插入 |
| `o` / `O` | 在下方 / 上方新开一行并插入 |
| `x` / `dd` | 删除一个字符 / 删除整行（`dd` 删掉的内容可以 `p` 粘贴） |
| `yy` / `p` | 复制当前行 / 粘贴到下一行 |
| `u` / `Ctrl+r` | 撤销 / 重做 |
| `gg` / `G` | 跳到第一行 / 最后一行 |
| `/keyword` / `?keyword` | 向下 / 向上搜索；`n` 下一个，`N` 上一个 |

### 命令模式

| 命令 | 功能 |
| --- | --- |
| `:w` / `:q` / `:wq` | 保存 / 退出（有改动会拒绝）/ 保存并退出 |
| `:q!` / `:wq!` | 不保存强制退出 / 强制保存退出 |
| `:set nu` | 显示行号 |
| `:noh` | 取消搜索高亮 |
| `:n` | 跳到第 n 行 |
| `:n1,n2d` | 删除第 n1 到 n2 行 |
| `:%s/old/new/g` | 全文替换；`%` 表示所有行，`g` 表示一行里的每一处 |

> [!WARNING]
> **易错**：
> - 不加 `g` 时每行只换**第一个**匹配；不加 `%` 时只换**光标所在行**。
> - 在编辑模式下直接输入 `:wq` 只会把这几个字符打进文件，要先按 `Esc`。

> [!TIP]
> **在服务器上**：改配置、改训练超参数时最常用的就是 `vim config.yaml` → `/lr` 找到那一行 → `i` 改 → `Esc` → `:wq`。

🧪 **读代码题**：文件内容如下，执行 `:2,3d` 再执行 `:%s/e/E/g`，文件变成什么？如果换成另一个文件 `cat cat` / `cat`（两行），执行 `:%s/cat/dog/` 呢？

```text
a
b
c
d
e
```

<details><summary>💡 看答案</summary>

第一个文件剩下三行 `a`、`d`、`E`：先删掉第 2–3 行（`b`、`c`），再把所有 `e` 换成 `E`。

第二个文件变成 `dog cat` 和 `dog`：没加 `g`，第一行只换了第一个 `cat`。

</details>

[↑ 回目录](#toc)

---

<a id="ch09"></a>

## 🐚 9. Shell 脚本基础

### 基本结构与运行

```bash
#!/bin/bash                  # 第一行 shebang：指定用 bash 解释
# 这是注释
echo "Hello World"
```

运行方式：`bash run.sh`（只要读权限），或 `chmod +x run.sh` 后 `./run.sh`（用 shebang 指定的解释器）。

### 变量与特殊变量

| 写法 | 作用 |
| --- | --- |
| `name="Linux"` | 赋值，等号两边**不能有空格** |
| `echo $name` / `echo ${name}` | 取值；变量名后面紧跟字母时必须用花括号，如 `${name}_v2` |
| `unset name` | 删除变量 |
| `now=$(date)` / ``now=`date` `` | 命令替换：把命令的输出赋给变量，推荐 `$()` |
| `$0` / `$1`…`$9` / `$#` / `$@` | 脚本名 / 第 1…9 个参数 / 参数个数 / 全部参数 |
| `$?` | 上一条命令的退出码，0 表示成功 |
| `cmd1 && cmd2` / `cmd1 \|\| cmd2` | cmd1 成功才执行 cmd2 / cmd1 失败才执行 cmd2 |

### 条件判断

```bash
a=3; b=5
if [ "$a" -eq "$b" ]; then
    echo "相等"
elif [ "$a" -gt "$b" ]; then
    echo "a 更大"
else
    echo "b 更大"     # 课件写的是「b 更小」，走到 else 时 a < b，见勘误
fi
# → b 更大
```

| 类型 | 运算符 |
| --- | --- |
| 数值比较 | `-eq` 等于，`-ne` 不等于，`-gt` 大于，`-lt` 小于，`-ge` 大于等于，`-le` 小于等于 |
| 字符串 | `=` 相等，`!=` 不等，`-z` 为空，`-n` 非空 |
| 文件 | `-f` 是普通文件，`-d` 是目录，`-e` 存在，`-r` 可读，`-x` 可执行 |

### 循环与函数

```bash
for i in 1 2 3 4 5; do echo "第 $i 次"; done

for ((i=1; i<=5; i++)); do echo "$i"; done   # C 风格，bash 专有

count=1
while [ $count -le 3 ]; do
    echo -n "$count "
    ((count++))
done
# → 1 2 3

greet() {
    local name=$1            # local：只在函数里有效，不影响外面的同名变量
    echo "Hello, $name"
}
greet "Alice"                # → Hello, Alice
```

> [!WARNING]
> **易错**：
> - `name = "Linux"`（等号两边有空格）会被当成「运行 `name` 命令」：`name: command not found`。
> - `[ ]` 的方括号里两边都要有空格；变量要加双引号。`a` 为空时 `[ $a -eq 3 ]` 变成 `[ -eq 3 ]`，报 `unary operator expected`。
> - Ubuntu 的 `sh` 是 dash，不认识 `for ((...))`、`((count++))` 这些 bash 语法：`sh loop.sh` 报 `Syntax error: Bad for loop variable`。带 `#!/bin/bash` 的脚本用 `bash run.sh` 或 `./run.sh` 运行。

> [!TIP]
> **在训练里**：把一组超参数实验写成脚本，一次跑完：
>
> ```bash
> #!/bin/bash
> for lr in 1e-3 1e-4; do
>     python -u train.py --lr $lr > "log_lr${lr}.txt" 2>&1 || echo "lr=$lr 失败"
> done
> ```

🧪 **读代码题**：把下面内容存为 `demo.sh`，执行 `bash demo.sh x y`，输出哪三行？

```bash
#!/bin/bash
greet() {
    local name=$1
    echo "Hello, $name"
}
name="Linux"
greet "Alice"
echo "$name"
echo "$0 $1 $#"
```

<details><summary>💡 看答案</summary>

```text
Hello, Alice
Linux
demo.sh x 2
```

函数里的 `$1` 是**函数**的第一个参数 `Alice`，函数外的 `$1` 是**脚本**的第一个参数 `x`；`local` 让函数里的 `name` 不会覆盖外面的 `Linux`；`$#` 是脚本参数个数 2。

</details>

[↑ 回目录](#toc)

---

## 速查：在 AutoDL 上跑一次训练用到哪些命令

| 环节 | 命令 | 章节 |
| --- | --- | --- |
| 登录服务器 | `ssh -p 端口 root@host` | [第 7 章](#ch07) |
| 上传数据、下载权重 | `scp -P 端口 [-r]` | [第 7 章](#ch07) |
| 进数据盘、看空间 | `cd /root/autodl-tmp`、`df -h`、`du -sh` | [第 2 章](#ch02)、[第 6 章](#ch06) |
| 装系统软件 | `apt update && apt install -y <包名>` | [第 1 章](#ch01) |
| 改配置 | `vim config.yaml` | [第 8 章](#ch08) |
| 写启动脚本 | `chmod +x run.sh`、`for` 循环、`$1` | [第 5 章](#ch05)、[第 9 章](#ch09) |
| 后台训练 | `nohup python -u train.py > train.log 2>&1 &` | [第 3 章](#ch03)、[第 6 章](#ch06) |
| 看日志 | `tail -f train.log`、`grep`、`awk` | [第 4 章](#ch04) |
| 看 GPU 和进程 | `nvidia-smi`、`pgrep -a python`、`top` | [第 6 章](#ch06) |
| 停掉训练 | `kill PID`，杀不掉再 `kill -9` | [第 6 章](#ch06) |

<a id="errata"></a>

## 课件勘误

| 课件页码 | 课件写法 | 正确写法 | 笔记位置 |
| --- | --- | --- | --- |
| 10 | `if` 示例的 `else` 分支输出「b 更小」 | 走到 `else` 说明 `a < b`，应为「b 更大」或「a 更小」 | [第 9 章](#ch09) |
| 10 | 命令替换写成一行 `` `command` 或 $(command) `` | 这一行不能直接运行，命令替换要配合赋值使用，如 `now=$(date)` | [第 9 章](#ch09) |
| 3 | `ls -l` 注释「= ll」，`ll` 注释「ls -al 的别名」，前后不一致 | Ubuntu 的 `~/.bashrc` 里是 `alias ll='ls -alF'` | [第 2 章](#ch02) |
| 1 | Windows 路径分隔符一栏为空，盘符显示成 `` C: ` D: ` `` | PDF 丢了反斜杠，应为 `\` 和 `C:\` `D:\` | [第 1 章](#ch01) |
| 7 | `ps -aux` | 不算错，能正常运行；惯用写法是不带横线的 `ps aux`（BSD 风格参数） | [第 6 章](#ch06) |
| 8 | `ifconfig`、`netstat -anp` | 不算错，但两者都属于 net-tools，新系统默认不装；现在常用 `ip addr`、`ss -tlnp` | [第 7 章](#ch07) |
