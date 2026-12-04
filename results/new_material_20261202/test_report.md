# 新 Excel 材料实测记录

测试时间：2026-12-02T21:01:42.892336+08:00

首次上传失败：Unknown worksheet dimensions。原解析器快照已复现该错误。修复后使用同一原始文件完成网页上传、审批、判定、M3推理和三个导出。

| 对象 | 加密状态 | 对象级结果 |
|---|---|---|
| DB-01 | TRUE | UNKNOWN（证据不足） |
| DB-02 | FALSE | FAIL（不符合） |
| DB-03 | FALSE | FAIL（不符合） |
| DB-04 | TRUE | UNKNOWN（证据不足） |

整体UNKNOWN；2项存储加密配置缺陷；4项待核查。AES只作为候选算法名称，未据此作出符合或不符合结论。

解析得到13个内容块、6条候选事实，审批4条加密状态。缺陷来源分别为Database工作表A3/B3、A4/B4，文件SHA-256见test_result.json。

修复：src/document_parser.py支持缺少工作表尺寸元数据的Excel，逐行推断范围并保留20000单元格矩形限制。原样例解析及超限稀疏工作表拒绝检查通过。

M3真实推理完成，引用字段仍输出对象数组，契约REVIEW_REQUIRED，错误Invalid reference type。严格校验和确定性报告保持有效。

实际下载文件补充校验：17/17通过。

本次仅验证新内容在固定表头下的处理，不代表已验证任意密评报告、语义抽取能力或未见格式适应性。未开展新问题RAG测试。

[openpyxl工作表尺寸说明](https://openpyxl.readthedocs.io/en/stable/optimized.html)
