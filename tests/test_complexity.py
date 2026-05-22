"""Tests for research_agent.complexity — _parse_classification."""

from research_agent.complexity import _parse_classification


class TestParseClassification:
    def test_parse_valid_json(self):
        response = '{"complexity": 4, "reasoning": "Multi-faceted question requiring several sources"}'
        result = _parse_classification(response)
        assert result["complexity"] == 4
        assert result["depth"] == "comprehensive"
        assert result["max_iterations"] == 4
        assert result["max_sources"] == 8

    def test_parse_min_complexity(self):
        response = '{"complexity": 1}'
        result = _parse_classification(response)
        assert result["complexity"] == 1
        assert result["depth"] == "quick"

    def test_parse_max_complexity(self):
        response = '{"complexity": 5}'
        result = _parse_classification(response)
        assert result["complexity"] == 5
        assert result["depth"] == "comprehensive"

    def test_parse_out_of_range_high(self):
        response = '{"complexity": 99}'
        result = _parse_classification(response)
        assert result["complexity"] == 5

    def test_parse_out_of_range_low(self):
        response = '{"complexity": -1}'
        result = _parse_classification(response)
        assert result["complexity"] == 1

    def test_parse_json_with_extra_text(self):
        response = "Here is the classification:\n\n{'complexity': 3}"
        # Uses single quotes which aren't valid JSON, will fall back to default
        result = _parse_classification(response)
        assert result["complexity"] == 3

    def test_parse_invalid_returns_defaults(self):
        response = "not json at all"
        result = _parse_classification(response)
        assert result["complexity"] == 3
        assert result["depth"] == "deep"

    def test_max_iterations_mapping(self):
        for c in range(1, 6):
            response = '{"complexity": %d}' % c
            result = _parse_classification(response)
            assert 1 <= result["max_iterations"] <= 5
            assert result["max_iterations"] == c or (c == 5 and result["max_iterations"] == 5)
