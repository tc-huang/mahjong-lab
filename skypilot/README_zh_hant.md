[English](README.md) | 繁體中文

```
sky launch --secret-file .env --env EXP=E001-R001 -r skypilot/train.yaml
```

`EXP` 指定要用的 `conf/experiment/<EXP>.yaml`。它沒有預設值，所以沒帶 `EXP` 的 launch 會在開任何 VM 之前就失敗。
