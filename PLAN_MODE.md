# Plan Mode

Agent 默认使用 Work Mode。空闲时，`/plan` 切到 Plan Mode，`/work` 切回 Work Mode。
切换保留 Conversation Context，不请求模型，不开始实施。
切回 Work 后，用户需另行提交实施指令。运行或清理期间，先取消并等待清理，再重新提交模式命令。

Plan Mode 允许 `read_file`、`find_files`、`search_content` 和受检查的 `run_command`。
每次模型请求都使用当前模式的提示和工具定义。
即使模型请求了隐藏的写工具，执行入口也会在参数验证后拒绝，返回 `plan_mode_denied`。
拒绝不产生工具开始事件和执行时长。结果回填后，模型可换用读取方式或提出澄清问题。
回复、工具输出和 `<plan>` 文字均不能切换模式或授权写入。

## 当前 Bash 范围

支持单条命令、普通单引号和双引号、字面转义，以及 `&&` 链。
检查器先解析整条调用，再检查每条命令的选项名称、参数个数和值。
全部通过后，将已检查的参数重新引用，交给 Bash 执行，保留 `&&` 的短路行为。
空参数仍是独立参数；引号中的 Shell 操作符只是文字。

| 命令 | 支持的读取形式举例 | 拒绝的形式举例 |
| --- | --- | --- |
| `pwd` | `pwd`、`pwd -P` | 多余的路径参数 |
| `ls` | `ls -la .` | 未列入规则的选项 |
| `cat` | `cat "notes with spaces.txt"`、`cat -n notes.txt` | 未知选项 |
| `head`、`tail` | `head -n 20 notes.txt`、`tail -n +2 notes.txt` | 缺少数量、非数字数量、持续跟随 |
| `wc` | `wc -l notes.txt` | 未列入规则的文件列表选项 |
| `grep` | `grep -nF 'TODO' notes.txt`、`grep -e '' notes.txt` | 平台含义有歧义的 `-Z`、解压及未知选项 |
| `rg` | `rg -n 'TODO' .`、`rg --files`、`rg -g '*.py' TODO .` | `--pre`、`--pre-glob`、`--hostname-bin`、压缩文件搜索 |
| `find` | `find . -maxdepth 2 -type f -name '*.py' -print` | `-delete`、`-exec`、`-execdir`、写文件动作 |
| `git` | `status --short`、`diff --stat`、`log --oneline -n 5`、`show HEAD:path`、`ls-files`；可带 `-C` | 写子命令、调用方的 `-c`、`--output`、外部 diff/textconv、签名验证、子模块递归 |

完整选项集合见 [plan_command.py](src/replux/tools/plan_command.py)。
长选项只匹配完整名称，不接受缩写。短选项检查组合形式、附带值和下一参数中的值。
`--` 后的内容按对应命令的文件或路径参数处理；`find` 使用单独的谓词与参数规则。
Git 的自定义 pretty format 暂不开放，避免签名占位符触发外部验证程序。
命令选项依赖本机实现；已检查的读取形式也可能由本机程序报告不支持。

Plan Bash 使用 `-p`，忽略 Bash 启动文件、继承的函数和 Shell 选项。
检查器清空 `GREP_OPTIONS`，为 ripgrep 加上 `--no-config`。
Git 禁用 pager、可选锁、自动获取缺失对象、fsmonitor、untracked cache、外部 diff、textconv、签名显示和子模块摘要，
并覆盖可能触发签名验证的默认 pretty format。Git 需支持 `--no-lazy-fetch`；旧版本会返回命令错误。
`status`、`diff` 和 `ls-files` 在执行前读取同一作用目录和环境的 Git 配置，包含 include。
若存在有效的非空 clean/process filter，或无法完整读取配置，则拒绝调用，避免读取过程执行过滤程序。
预检查移除仅对 `git config` 生效的 `GIT_CONFIG`，保留其他 Git 配置来源，并遵守较短的命令超时。
检查可被取消；清理完成前仍不能开始工具主体或新的 Turn。可改用文件读取工具及 `log`、`show`。
这些规则限制已知入口，不提供 OS sandbox；宿主的可执行文件和文件系统仍是可信运行环境。
命令仍独占工具执行位置，沿用原有超时、进程组回收、输出限制和会话日志。

管道、重定向、变量展开、命令替换、glob、brace expansion、循环和其他未知 Shell 形式当前会被拒绝。
管道与只读重定向由 ch04 的 06 票交付，可确定的变量展开由 07 票交付，正式 Plan 识别由 08 票交付。
测试、构建、安装和项目脚本需要切回 Work Mode 后另行提交任务。

## 参数规则依据

- [Bash quoting](https://www.gnu.org/software/bash/manual/html_node/Quoting.html)、
  [AND lists](https://www.gnu.org/software/bash/manual/html_node/Lists.html)、
  [`set -p`](https://www.gnu.org/software/bash/manual/html_node/The-Set-Builtin.html)。
- [GNU Coreutils](https://www.gnu.org/software/coreutils/manual/html_node/index.html) 的各命令选项，
  并核对本机 `/usr/share/man/man1/{ls,cat,head,tail,wc}.1` 的 BSD 实现。
- [GNU Grep options](https://www.gnu.org/software/grep/manual/html_node/Command_002dline-Options.html)，
  并核对本机 `/usr/share/man/man1/grep.1` 的 `GREP_OPTIONS` 与 `-Z`。
- [ripgrep flags](https://github.com/BurntSushi/ripgrep/blob/master/crates/core/flags/defs.rs)、
  [configuration](https://github.com/BurntSushi/ripgrep/blob/master/GUIDE.md#configuration-file)。
- [GNU Findutils](https://www.gnu.org/software/findutils/manual/html_node/find_html/Invoking-find.html)，
  并核对本机 `/usr/share/man/man1/find.1` 的读取谓词和写入动作。
- [Git global options](https://git-scm.com/docs/git)、[diff options](https://git-scm.com/docs/diff-options)、
  [pretty formats](https://git-scm.com/docs/pretty-formats)、[status](https://git-scm.com/docs/git-status)、
  [ls-files](https://git-scm.com/docs/git-ls-files)、[config](https://git-scm.com/docs/git-config) 与
  [filter attributes](https://git-scm.com/docs/gitattributes)。

规则通过两种协议的 Agent 集成测试验证，包含真实命令、拒绝前未启动 Bash 的探针、
受控 Git helper、index 内容与时间戳检查，以及下一次模型请求中的真实工具结果。
