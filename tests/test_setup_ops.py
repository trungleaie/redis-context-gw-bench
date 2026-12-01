from dashboard import setup_ops as ops


def test_model_name_validation_blocks_injection():
    for ok in ("qwen3.5:9b", "bge-m3", "library/llama3.1:8b-instruct-q4_K_M"):
        assert ops.valid_model_name(ok), ok
    for bad in ("", "qwen; rm -rf /", "$(whoami)", "a b", "--help", "x:y:z"):
        assert not ops.valid_model_name(bad), bad
    assert not ops.unload_model("bad name").ok


def test_package_versions_reads_requirements():
    rows = ops.package_versions()
    names = {r["gói"] for r in rows}
    assert {"ollama", "tiktoken", "redisvl", "streamlit"} <= names
    assert all(r["đã cài"] for r in rows)


def test_python_info_and_tiktoken():
    info = ops.python_info()
    assert info["version"].startswith("3.")
    assert ops.tiktoken_ready()[0]


def test_clear_results_only_touches_results_files(tmp_path):
    (tmp_path / "a.json").write_text("{}")
    (tmp_path / "a.md").write_text("#")
    (tmp_path / "keep.txt").write_text("x")
    assert ops.clear_results(tmp_path) == 2
    assert [p.name for p in tmp_path.iterdir()] == ["keep.txt"]


def test_missing_command_is_reported_not_raised():
    r = ops._run(["definitely-not-a-real-command-xyz"])
    assert not r.ok and "Không tìm thấy" in r.output
