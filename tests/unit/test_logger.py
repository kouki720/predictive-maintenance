
import logging

import src.common.logger as logger_module


def test_logger_writes_to_console_and_file(tmp_path, monkeypatch, capsys):
    # Use a temporary log file
    test_log_file = tmp_path / "test_pipeline.log"
    monkeypatch.setattr(logger_module, "LOG_FILE", test_log_file)

    logger = logger_module.get_logger("tests.test_logger")

    try:
        # Verify logger configuration
        assert logger.level == logging.INFO
        assert len(logger.handlers) == 2

        # Send test messages
        logger.info("INFO test message")
        logger.warning("WARNING test message")
        logger.error("ERROR test message")

        # Verify console output
        captured = capsys.readouterr()

        assert "INFO test message" in captured.err
        assert "WARNING test message" in captured.err
        assert "ERROR test message" in captured.err

        # Verify file output
        log_content = test_log_file.read_text(encoding="utf-8")

        assert "INFO test message" in log_content
        assert "WARNING test message" in log_content
        assert "ERROR test message" in log_content

    finally:
        # Clean up handlers after the test
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            handler.close()
