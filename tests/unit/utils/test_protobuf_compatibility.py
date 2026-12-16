"""Serialization contracts for supported protobuf runtimes."""

import json

import pytest
from google.protobuf import json_format
from google.protobuf.message import DecodeError
from opentelemetry.proto.trace.v1.trace_pb2 import Span

from arize._generated.protocol.flight import flight_pb2
from arize._generated.protocol.rec import public_pb2
from arize.spans.client import _message_to_dict


@pytest.mark.unit
def test_receiver_record_preserves_maps_wrappers_and_timestamps() -> None:
    record = public_pb2.Record(model_id="compatibility", prediction_id="row-1")
    record.prediction.timestamp.FromJsonString("2026-01-01T00:00:00Z")
    record.prediction.features["count"].int = 42
    record.is_generative_llm_record.value = False

    payload = json_format.MessageToDict(
        record, preserving_proto_field_name=True
    )

    assert payload == {
        "model_id": "compatibility",
        "prediction_id": "row-1",
        "prediction": {
            "timestamp": "2026-01-01T00:00:00Z",
            "features": {"count": {"int": "42"}},
        },
        "is_generative_llm_record": False,
    }
    assert public_pb2.Record.FromString(record.SerializeToString()) == record
    assert json_format.ParseDict(payload, public_pb2.Record()) == record


@pytest.mark.unit
def test_flight_request_preserves_oneof_and_json_field_names() -> None:
    request = flight_pb2.DoPutRequest()
    request.write_span_evaluation_request.external_model_id = "compatibility"
    request.write_span_evaluation_request.space_id = "test-space"

    payload = json_format.MessageToJson(request)

    assert json.loads(payload) == {
        "writeSpanEvaluationRequest": {
            "externalModelId": "compatibility",
            "spaceId": "test-space",
        }
    }
    restored = flight_pb2.DoPutRequest.FromString(request.SerializeToString())
    assert restored == request
    assert restored.WhichOneof("request") == "write_span_evaluation_request"
    assert json_format.Parse(payload, flight_pb2.DoPutRequest()) == request


@pytest.mark.unit
def test_otlp_span_conversion_preserves_ids_and_enum_names() -> None:
    span = Span(
        trace_id=b"\x01" * 16,
        span_id=b"\x02" * 8,
        name="compatibility",
        kind=Span.SPAN_KIND_CLIENT,
    )

    payload = _message_to_dict(span)

    assert payload == {
        "trace_id": "AQEBAQEBAQEBAQEBAQEBAQ==",
        "span_id": "AgICAgICAgI=",
        "name": "compatibility",
        "kind": "SPAN_KIND_CLIENT",
    }
    assert _message_to_dict(span, use_int_enums=True)["kind"] == 3
    assert json_format.ParseDict(payload, Span()) == span


@pytest.mark.unit
@pytest.mark.parametrize(
    "message_type", [public_pb2.Record, flight_pb2.DoPutRequest]
)
def test_truncated_wire_message_is_rejected(message_type) -> None:
    with pytest.raises(DecodeError):
        message_type.FromString(b"\x0a\x05x")
