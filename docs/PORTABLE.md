# Portable creator preview

Build a fresh directory with Go 1.23.x from the repository root.
The kit includes two CPU Linux binaries, a WASI Preview 1 module, a Node
runner, the NEX libraries, four examples, STUDIO documentation and notices.

```sh
D=$(mktemp -d)
sh tools/portable/build.sh "$D/kit"
(cd "$D" && zip -qr nex.zip kit)
# Optional, Linux with Python 3 and Node with WASI. Test after packaging.
python3 tests/portable_check.py "$D/kit"
```

See [agent instructions](../tools/portable/START.md). The normal updater
is excluded with the nexoffline build tag. Neither CLI is a sandbox.
Use trusted source in an isolated execution environment. Hosting and
execution quotas belong to the provider. This research kit is unsigned,
separate from releases and independent of Metal. NEX source defines the
scene. A text-only assistant can write source but needs an execution
tool to return pixels. The included scenes do not perform model inference.
