# Glide

用说话操作 Mac 的助手：常听模式下直接说「打开飞书，给某某发一句你好」，它读当前 App 的界面元素（辅助功能 AX tree）、让模型决定下一步、再用键鼠去点和输入。执行到一半你开口说「不对 / 停 / 改成……」，它会马上停住听你说。

- `app/`：Swift 菜单栏 App（读界面、键鼠、截图、录音、顶部状态浮层），只监听 127.0.0.1。
- `brain/`：Python 大脑（豆包流式语音识别、规划模型调用、任务循环）。

## 安装（5 分钟）

需要 macOS 14+、Xcode 命令行工具（`xcode-select --install`）和 [uv](https://docs.astral.sh/uv/)（`brew install uv`）。

1. 克隆仓库：`git clone https://github.com/lexmount/glide.git && cd glide`
2. 找维护者私下要一份 **`glide.conf`**（里面是 API key），放在仓库根目录。它在 `.gitignore` 里，不会被提交。格式见 `glide.conf.example`。
3. `make app`：安装配置到 `~/.config/glide/glide.conf`（权限 600），编译并打开 `/Applications/Glide.app`。
4. 第一次打开会请求权限，在 **系统设置 → 隐私与安全性** 里给 Glide 打开：**辅助功能**、**屏幕与系统录音**、**麦克风**。打开后从菜单栏 ◉ 退出 Glide 再重新打开。
5. `make check`：检查配置、模型、语音识别和权限，全部 ✓ 就可以用了。

第一次 `make app` 会在本机生成一个自签名证书（`Glide Local Signing`，存在单独的钥匙串里），以后重编译权限不会丢。

## 用法

| 操作 | 作用 |
| --- | --- |
| 连按两下右 Option | 开 / 关常听模式（菜单栏显示 `◉ 听`）。常听时直接说话，说话会打断正在做的事 |
| 按住右 Option 说话 | 按住说、松开执行 |
| 连按两下 Esc | 停止当前任务 |
| 菜单栏 ◉ → 输入任务… | 打字下任务 |

常听时：说「停 / 算了」结束任务；说「不对，改成……」会带着刚才做过的步骤重新做；「嗯、好的」之类会被忽略。

可以试的：
- 打开飞书，给 xxx 发一句你好 → 不对，撤回
- 新建一条备忘录，写一段周报 → 润色一下，再长一点
- 打开 Safari 搜一下今天北京的天气，告诉我
- 把这个窗口截图发给 xxx

## 配置

设置按顺序覆盖：`brain/glide_brain/config.py` 默认值 → `~/.config/glide/glide.conf`（团队配置） → `~/.config/glide/config.json`（个人覆盖，可选）。改了配置后，在菜单栏退出并重开 Glide。

语音识别的热词是自动生成的，不用自己设：
- 内置的 App 名和指令词；
- 执行任务时在屏幕上看到的名字；
- 如果装了并登录了 [lark-cli](https://github.com/larksuite/cli)，还会自动读取你最近的飞书会话名（人名、群名），30 分钟刷新一次。
  这能显著减少人名识别错误，强烈建议装上。`brain/.venv/bin/python -m glide_brain hotwords` 可以看当前热词。

## 常见问题

- **说话没反应、浮层不显示文字**：看 `~/Library/Logs/Glide/brain.log`。如果有 `mic: default input gives only silence`，说明默认麦克风（常见于蓝牙耳机）录到的是静音，Glide 已自动改用 Mac 内置麦克风，对着电脑说即可。
- **缺权限 / 权限明明开了却不生效**：在系统设置里把 Glide 的开关关掉再打开，然后重开 Glide。
- **规划或识别报错**：`make check` 会指出是哪个 key 或服务有问题。
- **看界面元素清单**：`make observe` 打印模型当前看到的元素。
- 常听时会持续把麦克风音频发到豆包识别服务（按时长计费），不用时请关掉。

## 安全

- `glide.conf` 含 API key：只私下传，不要提交、不要发到公开群。
- Glide 不会退出 App、关窗口、删文件（规则写在规划提示词里），也拒绝 `cmd+q`，但它确实会替你点击和发消息，发给别人的东西请留意。
