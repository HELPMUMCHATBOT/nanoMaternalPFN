def export_executorch(*args, **kwargs):
    raise NotImplementedError(
        "ExecuTorch/XNNPACK export requires runtime-specific "
        "graph validation; not implemented or benchmarked"
    )
