English | [繁體中文](README_zh_hant.md)

```
sky launch --secret-file .env --env EXP=E001-R001 -r skypilot/train.yaml
```

`EXP` picks `conf/experiment/<EXP>.yaml`. It has no default, so a launch without
it fails before any VM is provisioned.
