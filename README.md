# 文本批量分析工具

一个支持中文文本批量处理的分析工具，提供：

- 停用词统计与候选停用词生成
- 词频分析与词云生成
- 阈值报警机制
- 单文件可读性与情感分析
- 分类/子分类递归统计（支持任意层级）
- 灵活的输出目录风格（层级式 / 扁平化）

## 功能特性

1. **停用词统计**
   - 计算停用词占比
   - 自动生成候选停用词列表（Top N）
   - 阈值超限自动记录到 `alerts.csv`

2. **词频分析**
   - 停用词过滤后的高频词 Top 20
   - 输出 CSV 和词云 PNG

3. **单文件分析（可选）**
   - 情感分析（基于 [SnowNLP](https://github.com/isnowfy/snownlp)）
   - 可读性指标（基于 [textstat](https://github.com/shivam5992/textstat)）
   - 自动分句与统计

4. **目录结构支持**
   - **大分类**：仅包含子文件夹
   - **小分类**：仅包含有效文本文件
   - 非法目录结构（既有文件又有子目录）会报警并按大分类逻辑处理
   - 空分类会提示警告

5. **输出风格**
   - `hierarchical`（层级式）：按原目录结构生成结果文件
   - `flat`（扁平化）：所有结果在 `results` 根目录下，以分隔符拼接目录名

6. **统计汇总**
   - 每个分类输出一份统计文件
   - 最终生成全局统计（`summary_by_category.csv`、`textstat.json`）

---

## 安装

```bash
git clone <repo-url>
cd <repo-folder>
pip install -r requirements.txt
````

依赖主要包括：

- jieba
- matplotlib
- pandas
- wordcloud
- snownlp
- textstat

---

## 使用方法

### 基本运行

```bash
python main.py
```

### 配置参数

可在 `config.py` 中修改：

- `ROOT_FOLDER`：待分析的文本根目录
- `OUTPUT_STYLE`：`hierarchical` 或 `flat`
- `FLAT_SEP`：扁平化输出的分隔符（默认为 `.`）
- `CLEAR_RESULTS_BEFORE_RUN`：运行前是否自动清空 results 目录
- `ENABLE_PER_FILE_STATS`：是否启用单文件详细分析
- `STOPWORD_ALERT_THRESHOLD`：停用词占比报警阈值
- `TOP_STOPWORD_CANDIDATES`：候选停用词列表数量

---

## 目录示例

```txt
texts/
   创作/
       早期/    # 小分类
          a.txt
          b.txt
       晚期/    # 小分类
          c.txt
          d.txt
   笔记/
      随笔/
         e.txt
```

---

## 输出示例

### 层级式（hierarchical）

```txt
results/
  创作/
    早期/
      stopword_stats.csv
      top20_filtered.csv
      wordcloud.png
    晚期/
      ...
    stopword_stats.csv  # 创作大分类的总统计
    top20_filtered.csv
    wordcloud.png
```

### 扁平化（flat）

```txt
results/
  创作.早期.stopword_stats.csv
  创作.早期.top20_filtered.csv
  创作.stopword_stats.csv
  ...
```

---

## 其他说明

- **alerts.csv**：记录所有触发停用词占比阈值的分类
- **summary\_by\_category.csv**：所有分类的统计汇总
- **textstat.json**：全局所有文本文件可读性和情感分析的平均值
- **\_\_pycache\_\_ 文件夹**：Python 自动生成的字节码缓存，可删，可在 `.gitignore` 中忽略

---

## 任务自动化（可选）

可用 [`just`](https://github.com/casey/just) 工具简化命令：

```makefile
run:
    python main.py

clean:
    rm -rf results

rerun:
    just clean
    just run
```

---

## 许可证

MIT License
