# README

一句话：把一张 224×224 的图片变成 512 个数。只用 NumPy，不训练，只走一遍前向。

杨崴 / 2025681065 / Python 程序设计

## 怎么跑

Python 3.10 以上。先装依赖，终端里执行 `pip install -r requirements.txt`。

![安装依赖](pip.png)

然后在项目根目录跑两条命令：先 `python check.py --stage all` 检查写得对不对，再 `python run.py --output output_tokens.npz` 生成结果。

![生成特征文件](run.png)

没装依赖就跑会报 `No module named 'numpy'`，回去跑那条 pip。

## 跑对了是什么样

第一条命令会打印 8 行，每行都带 PASS，最后一行是 `Requested numerical checks passed.`。

![八项检查全部通过](check.png)

数字在不同电脑上会差几位，CPU 算小数的方式不完全一样，只要还是 PASS 就算对。第二条命令会写出 `output_tokens.npz`，里面是 10 张图的特征。

`batch` 那关故意只喂 3 张图、顺序还是乱的，专门抓“把 50、12 写死”的写法。前面几关能过，到这关会报形状不对。

## 我改了什么

只动了 `image_encoder.py`，六个 TODO：切块、拆多头、注意力、mlp、拼 CLS 和位置、取 CLS 投到 512 维。其余文件、权重、图片都是课程给的，没碰。

原来那些 `raise NotImplementedError` 要删掉，`check.py` 就是靠找这些语句判断有没有写完的。

## 结果怎么用

`output_tokens.npz` 里有两个东西：`ids` 是 10 个图名，`output_tokens` 是 10×512 的特征，每行长度为 1。

因为已经单位化，特征矩阵乘自己的转置就是余弦相似度，对角线上全 1。



## 报错怎么办

| 报错 | 怎么办 |
|---|---|
| `No module named 'numpy'` | 依赖没装，先跑 `pip install -r requirements.txt` |
| `INCOMPLETE: TODO-x` | 那个 TODO 里还留着 `raise NotImplementedError` |
| `FAIL: use float32` | 混进了 `np.sqrt(...)` 这种返回 64 位小数的写法 |
| `FAIL: shape ...` | 加 `--stage 关卡名` 单独定位那一关 |
| `FAIL: values differ` | 多半是权重该转置的没转 |

## 没做的

只测过 224 这个尺寸，只跑过 32 位浮点，没跟 64 位比过。
