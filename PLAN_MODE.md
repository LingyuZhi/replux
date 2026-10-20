# Plan Mode

Agent 默认使用 Work Mode。空闲时，`/plan` 切到 Plan Mode，`/work` 切回 Work Mode。
切换保留 Conversation Context，不请求模型，不开始实施。
切回 Work 后，用户需另行提交实施指令。运行或清理期间，先取消并等待清理，再重新提交模式命令。

Plan Mode 允许 `read_file`、`find_files`、`search_content` 和受检查的 `run_command`。
每次模型请求都使用当前模式的提示和工具定义。
即使模型请求了隐藏的写工具，执行入口也会在参数验证后拒绝，返回 `plan_mode_denied`。
拒绝不产生工具开始事件和执行时长。结果回填后，模型可换用读取方式或提出澄清问题。
回复、工具输出和 `<plan>` 文字均不能切换模式或授权写入。

## 文本 Plan

Plan Mode 可以先用普通 Reply 提出澄清问题。用户回答后，Agent 在新的 Turn 中继续规划。
正式 Plan 使用 `<plan>...</plan>` 交付，Markdown 正文包含目标、实施步骤和验证方式。
只有完整最终响应中的单个、闭合、非空计划块才形成正式 Plan；带工具调用的中间响应不交付 Plan。

TUI 流式显示正文，隐藏交付标记；完成后将已有正文标为 `Plan`，不会重复追加。
原生模型响应和后续 Conversation Context 保留原始标记。
没有标记的普通 Reply 不报格式错误。未闭合、空块或多个块保留可读正文，显示英文格式通知，
Turn 正常结束，不自动重试。请求失败、截断和取消仍按实际原因结束，Step 上限也不交付正式 Plan。
交付 Plan、格式回退或澄清后仍保持 Plan Mode。继续修改计划可以直接提交新输入；
实施时先用 `/work` 切换模式，再提交实施指令。

## 多 Step 与取消

一次输入可以执行多个 Step，根据工具结果继续探索或修正调用，再交付 Reply 或 Plan。
相邻且允许并发的读取最多同时执行四项；Bash 即使通过只读检查，也要等待前一组结束，
完成后才开始后一组。预期工具失败会回填给模型；当前读组完成后，本批后续调用标为 `Skipped`。

每个 Turn 最多请求模型 50 次，最终纯文本请求也计数。第 50 次响应带工具调用时，
执行并保留这批结果，随后显示 `Step limit reached`，不会追加总结请求或交付正式 Plan。
用户可提交新输入继续处理。正常结束只表示交流流程结束，工具失败仍单独显示。

执行期间按 `Ctrl+C` 取消，界面保持 `Cancelling…`，直到模型流、文件操作线程和命令进程组清理完毕。
清理期间可编辑草稿；新任务和模式切换需等待清理结束，再重新提交。重复取消也会等待清理。
取消、失败或关闭事件消费者后，已完成写入和真实工具结果仍可在下一 Turn 回放，已发生修改不会回滚。
半截最终 Reply 不进入后续上下文；尚未开始工具执行的中断轮次需重新提交完整问题。
空闲时按 `Ctrl+C` 退出，应用等待资源关闭并清理本次会话的命令日志。

## 当前 Bash 范围

支持单条命令、普通单引号和双引号、字面转义、`$NAME` 与 `${NAME}` 环境变量展开、
`&&` 链、`|` 管道及下表中的只读重定向。
检查器先解析整条调用，再检查所有管道段的命令、选项名称、参数个数、值和重定向目标。
全部通过后，将已检查的参数和目标重新引用，交给 Bash 执行。
任一段或目标不通过时，整次调用不启动，包括前面的 `&&` 组。
执行保留 Bash 的管道与短路语义：管道状态取最后一段，`&&` 仅在前一组成功时运行后一组。
空参数仍是独立参数；引号中的 Shell 操作符只是文字。

| 重定向 | 允许案例 | 检查规则 |
| --- | --- | --- |
| 输入文件 | `cat < notes.txt`、`< "$PLAN_FIXTURE" head -n 2` | 可放在命令前、参数之间或命令后；展开后必须恰好为一个路径参数 |
| 复制描述符 | `ls missing.txt 2>&1 \| grep missing.txt`、`cat 3<notes.txt <&3` | 按源码顺序检查每个描述符的已知读写方向 |
| 关闭描述符 | `cat 3<notes.txt <&3 3<&-` | 关闭后不能再作为复制来源 |

描述符仅支持 `0` 到 `9`。首段的标准输入沿用工具的关闭状态，后续管道段有可读的标准输入。
标准输出和标准错误是已知的输出描述符。通过 `<` 打开的描述符是已知的输入描述符。
描述符状态仅属于当前命令，不跨管道段或 `&&` 组继承。
紧贴重定向操作符且未加引号的数字才是描述符；`cat '2'<notes.txt` 中的 `2` 仍是文件参数。
重定向次序保持不变，例如 `cat 3<a.txt <&3 3<b.txt` 仍从 `a.txt` 读取。

变量从本次调用的环境快照取值。相同快照也用于每次 Git 配置预检查和最终 Bash 进程，
避免检查期间宿主环境变化造成检查对象与执行对象不同。
支持普通变量名，包括字母、数字和下划线，首字符不能为数字。
`cat "$PLAN_FIXTURE"`、`cat "${PLAN_FIXTURE}"` 保留路径中的空格；
`$PLAN_READER <"$PLAN_FIXTURE" | grep -nF "$PLAN_PATTERN"` 会检查展开后的命令、参数和目标。
变量也可提供已允许的选项、选项值或描述符来源，例如 `head -n "$PLAN_LINES"`、`ls 2>&$PLAN_FD`。

双引号中的展开保留一个参数，包括空字符串。单引号与转义的 `$` 保留文字。
未加引号的展开按 Bash 启动时的空格、Tab 和换行分词；空值消失。
普通未设置变量视为空值。空引号与非空展开相邻时，遵守 Bash 的空参数移除规则。
例如变量值为 ` a b ` 时，`cat pre${PLAN_VALUE}post` 有四个文件参数：`pre`、`a`、`b`、`post`。
参数拼接与最大变量名匹配遵守 Bash 规则；需要边界时请用花括号。
变量值中的引号、反斜杠、`&&`、`|`、`$()` 等不会再次作为 Shell 源码解析。
来自变量的数字也不会成为重定向左侧的描述符编号。

未加引号的值若含 `*`、`?` 或 `[`，会因未支持的文件名展开字符而拒绝；引用后可作为文字参数。
重定向目标展开为零个或多个参数时，整次调用在执行前拒绝。
宿主环境含 `POSIXLY_CORRECT`（包括空值）时，沿用 Bash 的 POSIX 模式：
非交互重定向目标不分词，目标中的空格保留；命令参数仍按正常分词规则处理。
未引用的空重定向目标仍在执行前拒绝，引用的空路径则保留为空路径。
POSIX 模式下，同一命令参数若混合未引用变量和引号片段，会明确拒绝，请引用整个参数；
这类空参数边界随 Bash 模式和版本有差异。单独的未引用变量及完整引用的参数仍可使用。
动态或由 Bash 管理的变量（如 `PWD`、`SHLVL`、`IFS`、`RANDOM`、`_`、`BASH*`、`COMP_*`）拒绝展开；
未设置且可能由 Bash 初始化的 `HOME`、`PATH`、`TERM` 也拒绝展开。读取当前目录请用 `pwd`。
默认值、赋值、间接引用、数组、长度、替换等 `${...}` 表达式和特殊、位置参数不在支持范围。
检查过程不运行原始脚本求值；全部通过后，Bash 只接收已检查并重新引用的参数和目标。

普通文件的 `>`、`>>`、`>|`、`<>`、`&>`、`&>>` 及 `>&filename` 均拒绝，包括前置和中间位置。
未知或方向不符的描述符、描述符移动、here document 和 here string 也拒绝。
输入目标不接受 Bash 的 `/dev/tcp/`、`/dev/udp/` 网络路径，也不接受 `/dev/fd/` 和
`/dev/stdin`、`/dev/stdout`、`/dev/stderr` 描述符路径；复制描述符请用受检查的 `<&` 或 `>&`。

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

`||`、`|&`、命令替换、glob、brace expansion、循环和其他未知 Shell 形式当前会被拒绝。
测试、构建、安装和项目脚本需要切回 Work Mode 后另行提交任务。

## 参数规则依据

- [Bash quoting](https://www.gnu.org/software/bash/manual/html_node/Quoting.html)、
  [pipelines](https://www.gnu.org/software/bash/manual/html_node/Pipelines.html)、
  [redirections](https://www.gnu.org/software/bash/manual/html_node/Redirections.html)、
  [AND lists](https://www.gnu.org/software/bash/manual/html_node/Lists.html)、
  [parameter expansion](https://www.gnu.org/software/bash/manual/html_node/Shell-Parameter-Expansion.html)、
  [word splitting](https://www.gnu.org/software/bash/manual/html_node/Word-Splitting.html)、
  [filename expansion](https://www.gnu.org/software/bash/manual/html_node/Filename-Expansion.html)、
  [environment](https://www.gnu.org/software/bash/manual/html_node/Environment.html)、
  [Bash variables](https://www.gnu.org/software/bash/manual/html_node/Bash-Variables.html)、
  [POSIX mode](https://www.gnu.org/software/bash/manual/html_node/Bash-POSIX-Mode.html)、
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
输入目标与描述符顺序、管道末段状态、受控 Git helper、index 内容与时间戳检查，
以及下一次模型请求中的真实工具结果。变量测试还覆盖真实可执行程序收到的参数、
空值和转义、展开后的 find/Git 规则，以及配置预检查期间环境改变后仍使用同一快照。
TUI 验证包含变量组合、拒绝后继续探索及真实管道输出。
