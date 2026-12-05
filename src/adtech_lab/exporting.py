from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from adtech_lab.common import write_json
from adtech_lab.data import Record, synthetic_records
from adtech_lab.models import Predictor, ProbabilityModel


def triton_config(
    name: str, backend: str, *, max_batch: int = 64, queue_delay_us: int = 200
) -> str:
    platform = 'backend: "onnxruntime"' if backend == "onnx" else 'platform: "tensorrt_plan"'
    kind = "KIND_CPU" if backend == "onnx" else "KIND_GPU"
    preferred = ", ".join(str(value) for value in (8, 32, 64) if value <= max_batch)
    dynamic = ""
    if queue_delay_us >= 0:
        dynamic = (
            "\ndynamic_batching {\n"
            + (f"  preferred_batch_size: [ {preferred} ]\n" if preferred else "")
            + f"  max_queue_delay_microseconds: {queue_delay_us}\n"
            + "  default_queue_policy { max_queue_size: 128 }\n"
            + "}\n"
        )
    return (
        f'name: "{name}"\n{platform}\nmax_batch_size: {max_batch}\n'
        'input [\n  { name: "dense" data_type: TYPE_FP32 dims: [ 13 ] },\n'
        '  { name: "categorical" data_type: TYPE_INT64 dims: [ 26 ] }\n]\n'
        'output [ { name: "probabilities" data_type: TYPE_FP32 dims: [ 1 ] } ]\n'
        f"instance_group [ {{ count: 1 kind: {kind} }} ]\n{dynamic}"
    )


def export_checkpoint(
    checkpoint: str,
    output_dir: str,
    max_batch: int = 64,
    queue_delay_us: int = 200,
    *,
    records: list[Record] | None = None,
) -> dict:
    if max_batch < 1 or queue_delay_us < -1:
        raise ValueError("max_batch must be positive; queue_delay_us must be >= -1")
    predictor = Predictor(checkpoint)
    input_source = "provided_records" if records is not None else "synthetic_records_seed_42"
    if records is None:
        records = synthetic_records(max(64, max_batch))
    if len(records) < max_batch:
        raise ValueError("Supplied export records must cover max_batch")
    dense, categorical = predictor.preprocessor.transform(records)
    output = Path(output_dir)
    onnx_name = f"{predictor.target}_onnx"
    trt_name = f"{predictor.target}_trt"
    onnx_dir = output / onnx_name
    trt_dir = output / trt_name
    if (trt_dir / "1" / "model.plan").exists():
        raise ValueError(
            "A TensorRT engine already exists in this output. Use a new output directory "
            "or explicitly remove the old engine before exporting a replacement checkpoint."
        )
    (onnx_dir / "1").mkdir(parents=True, exist_ok=True)
    (trt_dir / "1").mkdir(parents=True, exist_ok=True)
    inputs_dir = output.parent / "benchmark-inputs"
    for batch in (1, 8, 32, 64):
        if batch <= max_batch:
            batch_dir = inputs_dir / f"batch-{batch}"
            batch_dir.mkdir(parents=True, exist_ok=True)
            dense[:batch].astype("<f4").tofile(batch_dir / "dense.bin")
            categorical[:batch].astype("<i8").tofile(batch_dir / "categorical.bin")
    model = ProbabilityModel(predictor.model).eval()
    onnx_path = onnx_dir / "1" / "model.onnx"
    torch.onnx.export(
        model,
        (torch.from_numpy(dense[:1]), torch.from_numpy(categorical[:1])),
        str(onnx_path),
        input_names=["dense", "categorical"],
        output_names=["probabilities"],
        dynamic_axes={
            "dense": {0: "batch"},
            "categorical": {0: "batch"},
            "probabilities": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(onnx_path))
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    parity = []
    for batch in sorted({value for value in (1, 8, 32, 64, max_batch) if value <= max_batch}):
        expected = predictor.predict(records[:batch])
        actual = session.run(
            ["probabilities"], {"dense": dense[:batch], "categorical": categorical[:batch]}
        )[0].reshape(-1)
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        parity.append(
            {"batch_size": batch, "max_absolute_error": float(np.abs(actual - expected).max())}
        )
    (onnx_dir / "config.pbtxt").write_text(
        triton_config(onnx_name, "onnx", max_batch=max_batch, queue_delay_us=queue_delay_us),
        encoding="utf-8",
    )
    (trt_dir / "config.pbtxt").write_text(
        triton_config(trt_name, "tensorrt", max_batch=max_batch, queue_delay_us=queue_delay_us),
        encoding="utf-8",
    )
    result = {
        "checkpoint": checkpoint,
        "preprocessor": predictor.preprocessor.to_dict(),
        "onnx_path": str(onnx_path),
        "onnxruntime_cpu_parity": parity,
        "max_batch_size": max_batch,
        "triton_queue_delay_us": queue_delay_us,
        "tensorrt_engine_path": str(trt_dir / "1" / "model.plan"),
        "tensorrt_status": "NOT BUILT; build on the target GPU with a matching TensorRT version",
        "triton_status": "NOT STARTED",
        "benchmark_input_directory": str(inputs_dir),
        "benchmark_input_source": input_source,
    }
    write_json(output / "export.json", result)
    return result
