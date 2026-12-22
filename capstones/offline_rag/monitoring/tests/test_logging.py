"""Tests for structured logging."""

import json
import logging
import pytest
from monitoring.logging import (
    StructuredFormatter,
    ConsoleFormatter,
    setup_structured_logging,
    get_logger,
    TimingContext,
)
from monitoring.config import MonitoringConfig


class TestStructuredFormatter:
    """Test suite for StructuredFormatter."""

    def test_format_basic(self):
        """Test basic log formatting."""
        formatter = StructuredFormatter(service_name="test-service")
        record = logging.LogRecord(
            name="test.logger",
            level=logging.INFO,
            pathname="test.py",
            lineno=42,
            msg="Test message",
            args=(),
            exc_info=None,
        )

        output = formatter.format(record)
        parsed = json.loads(output)

        assert parsed["level"] == "INFO"
        assert parsed["message"] == "Test message"
        assert parsed["service"] == "test-service"
        assert parsed["line"] == 42

    def test_format_with_exception(self):
        """Test formatting with exception info."""
        formatter = StructuredFormatter()

        try:
            raise ValueError("Test error")
        except ValueError:
            import sys
            exc_info = sys.exc_info()

        record = logging.LogRecord(
            name="test",
            level=logging.ERROR,
            pathname="test.py",
            lineno=1,
            msg="Error occurred",
            args=(),
            exc_info=exc_info,
        )

        output = formatter.format(record)
        parsed = json.loads(output)

        assert "exception" in parsed
        assert parsed["exception"]["type"] == "ValueError"

    def test_format_with_extra_fields(self):
        """Test formatting with extra fields."""
        formatter = StructuredFormatter()
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="Test",
            args=(),
            exc_info=None,
        )
        record.custom_field = "custom_value"
        record.request_id = "abc123"

        output = formatter.format(record)
        parsed = json.loads(output)

        assert parsed["custom_field"] == "custom_value"
        assert parsed["request_id"] == "abc123"


class TestConsoleFormatter:
    """Test suite for ConsoleFormatter."""

    def test_format_with_colors(self):
        """Test console formatting with colors."""
        formatter = ConsoleFormatter(use_colors=True)
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="Test message",
            args=(),
            exc_info=None,
        )

        output = formatter.format(record)

        # Should contain ANSI color codes
        assert "\033[" in output
        assert "Test message" in output

    def test_format_without_colors(self):
        """Test console formatting without colors."""
        formatter = ConsoleFormatter(use_colors=False)
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="Test message",
            args=(),
            exc_info=None,
        )

        output = formatter.format(record)

        # Should not contain ANSI color codes
        assert "\033[" not in output
        assert "Test message" in output


class TestSetupLogging:
    """Test suite for setup_structured_logging."""

    def test_setup_json_logging(self):
        """Test setting up JSON logging."""
        config = MonitoringConfig(log_format="json", log_level="DEBUG")
        logger = setup_structured_logging(config)

        assert logger.level == logging.DEBUG
        assert len(logger.handlers) > 0

    def test_setup_console_logging(self):
        """Test setting up console logging."""
        config = MonitoringConfig(log_format="console")
        logger = setup_structured_logging(config)

        assert len(logger.handlers) > 0

    def test_get_logger(self):
        """Test getting a logger instance."""
        logger = get_logger("test.module")
        assert logger.name == "test.module"
        assert isinstance(logger, logging.Logger)


class TestTimingContext:
    """Test suite for TimingContext."""

    def test_timing_context_basic(self):
        """Test basic timing context."""
        logger = logging.getLogger("test.timing")

        with TimingContext("test_operation", logger=logger) as ctx:
            # Simulate some work
            pass

        assert ctx.duration is not None
        assert ctx.duration >= 0

    def test_timing_context_with_exception(self):
        """Test timing context with exception."""
        logger = logging.getLogger("test.timing")

        with pytest.raises(ValueError):
            with TimingContext("failing_operation", logger=logger) as ctx:
                raise ValueError("Test error")

        assert ctx.duration is not None

    def test_timing_context_with_extra_fields(self):
        """Test timing context with extra fields."""
        logger = logging.getLogger("test.timing")

        with TimingContext(
            "operation",
            logger=logger,
            user_id="123",
            query_type="search",
        ) as ctx:
            pass

        assert ctx.duration is not None