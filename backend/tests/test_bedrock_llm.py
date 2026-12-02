from tests.conftest import FakeAWS


def test_converse_request_and_usage(settings_env, fake_aws):
    settings_env(llm_provider="bedrock", use_llm="true", bedrock_llm_model_id="anthropic.claude-haiku-5-5")
    fake = fake_aws(FakeAWS(converse={
        "output": {"message": {"role": "assistant", "content": [{"text": "Watch "}, {"text": "**Jersey**"}]}},
        "usage": {"inputTokens": 120, "outputTokens": 8},
        "stopReason": "end_turn",
    }))
    from app.services.llm_service import get_llm_service
    llm = get_llm_service()
    assert llm.enabled and llm.provider == "bedrock"

    out = llm.generate("recommend a sports drama", system="be brief", max_tokens=50)
    assert out == "Watch **Jersey**"
    op, kw = fake.calls[0]
    assert op == "converse"
    assert kw["modelId"] == "anthropic.claude-haiku-5-5"
    assert kw["system"] == [{"text": "be brief"}]
    assert kw["messages"][0]["content"][0]["text"] == "recommend a sports drama"
    assert kw["inferenceConfig"]["maxTokens"] == 50
    assert (llm.usage.input_tokens, llm.usage.output_tokens, llm.usage.calls) == (120, 8, 1)


def test_bedrock_failure_falls_back_to_empty(settings_env, fake_aws):
    settings_env(llm_provider="bedrock", use_llm="true")
    fake_aws(FakeAWS(converse=RuntimeError("AccessDeniedException")))
    from app.services.llm_service import get_llm_service
    assert get_llm_service().generate("hi") == ""


def test_llm_disabled_without_use_llm(settings_env):
    settings_env(llm_provider="bedrock", use_llm="false")
    from app.services.llm_service import get_llm_service
    assert not get_llm_service().enabled
