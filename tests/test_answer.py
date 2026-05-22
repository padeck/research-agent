"""Tests for research_agent.answer — _parse_answer, answer_to_markdown, answer_to_json."""

from research_agent.answer import _parse_answer, answer_to_markdown, answer_to_json, Answer


class TestParseAnswer:
    def test_parse_json(self):
        response = '{"answer": "42", "confidence": 0.9, "confidence_reasoning": "clear", "uncertainties": []}'
        result = _parse_answer(response)
        assert result["answer"] == "42"
        assert result["confidence"] == 0.9

    def test_parse_markdown_style(self):
        response = "## Answer\nThe sky is blue.\n## Confidence\nHigh confidence because of physics."
        result = _parse_answer(response)
        assert "sky is blue" in result["answer"]
        assert "High confidence" in result["confidence_reasoning"]

    def test_parse_fallback(self):
        response = "Just some plain text response."
        result = _parse_answer(response)
        assert result["answer"] == response

    def test_parse_uncertainties(self):
        response = "## Answer\nIt depends.\n## Uncertainties\n- weather\n- timing"
        result = _parse_answer(response)
        assert "weather" in result["uncertainties"]
        assert "timing" in result["uncertainties"]

    def test_confidence_heuristic_high(self):
        response = "## Answer\nSomething\n## Confidence\nHigh confidence"
        result = _parse_answer(response)
        assert result["confidence"] == 0.85

    def test_confidence_heuristic_low(self):
        response = "## Answer\nSomething\n## Confidence\nLow confidence"
        result = _parse_answer(response)
        assert result["confidence"] == 0.4


class TestAnswerToMarkdown:
    def test_basic_conversion(self):
        answer = Answer(
            question="Test?",
            direct_answer="This is the answer.",
            confidence=0.85,
            confidence_reasoning="Good sources.",
            sources=[{"title": "Source A", "url": "https://a.com", "type": "web"}],
        )
        md = answer_to_markdown(answer)
        assert "Test?" in md
        assert "85%" in md
        assert "This is the answer." in md
        assert "Source A" in md
        assert "https://a.com" in md

    def test_lists_uncertainties(self):
        answer = Answer(
            question="Q?",
            direct_answer="Ans",
            confidence=0.5,
            uncertainties=["Missing data"],
        )
        md = answer_to_markdown(answer)
        assert "Missing data" in md

    def test_lists_conflicting_evidence(self):
        answer = Answer(
            question="Q?",
            direct_answer="Ans",
            confidence=0.5,
            conflicting_evidence=[{"title": "Conflict", "claims": ["claim1"]}],
            sources=[{"title": "Conflict", "url": "https://x.com", "type": "web"}],
        )
        md = answer_to_markdown(answer)
        assert "Conflict" in md
        assert "claim1" in md


class TestAnswerToJson:
    def test_basic_json(self):
        answer = Answer(
            question="Q?",
            direct_answer="A",
            confidence=0.7,
            confidence_reasoning="moderate",
            sources=[{"title": "S", "url": "https://s", "type": "web"}],
        )
        import json
        data = json.loads(answer_to_json(answer))
        assert data["question"] == "Q?"
        assert data["answer"] == "A"
        assert data["confidence"] == 0.7

    def test_includes_iterations(self):
        answer = Answer(question="Q?", direct_answer="A", confidence=0.5, iterations=3)
        import json
        data = json.loads(answer_to_json(answer))
        assert data["iterations"] == 3
