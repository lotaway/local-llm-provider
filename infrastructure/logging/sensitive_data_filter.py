import logging

from domain.sensitive_data import redact_persisted_data, redact_persisted_text


_STANDARD_RECORD_FIELDS = frozenset(logging.makeLogRecord({}).__dict__)


class SensitiveDataLogFilter(logging.Filter):
    def filter(self, record):
        record.msg = redact_persisted_text(record.getMessage())
        record.args = ()
        if record.exc_info:
            record.exc_text = redact_persisted_text(logging.Formatter().formatException(record.exc_info))
            record.exc_info = None
        if record.stack_info:
            record.stack_info = redact_persisted_text(record.stack_info)
        for key in set(record.__dict__) - _STANDARD_RECORD_FIELDS:
            setattr(record, key, redact_persisted_data({key: getattr(record, key)})[key])
        return True


def install_sensitive_data_log_filter():
    root = logging.getLogger()
    for handler in root.handlers:
        handler.addFilter(SensitiveDataLogFilter())
