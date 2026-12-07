import smtplib

from parkwise.config import Settings
from parkwise.hitl.mailer import Email, NullMailer, SmtpMailer, get_mailer

EMAIL = Email("admin@parkwise.local", "[ParkWise] Approval needed", "plain text", "<p>html</p>")


class FakeSMTP:
    sent: list = []

    def __init__(self, host, port, timeout):
        self.host, self.port = host, port

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def starttls(self):
        self.tls = True

    def login(self, user, password):
        FakeSMTP.login_as = user

    def send_message(self, msg):
        FakeSMTP.sent.append(msg)


def test_smtp_mailer_sends_text_and_html(monkeypatch):
    FakeSMTP.sent = []
    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)
    mailer = SmtpMailer("mailpit", 1025, "ParkWise <bot@parkwise.local>", user="u", password="p")
    assert mailer.send(EMAIL) == "sent"
    msg = FakeSMTP.sent[0]
    assert msg["To"] == "admin@parkwise.local" and msg["Subject"] == EMAIL.subject
    assert {p.get_content_type() for p in msg.iter_parts()} == {"text/plain", "text/html"}
    assert FakeSMTP.login_as == "u"


def test_smtp_failure_is_reported_not_raised(monkeypatch):
    def refuse(*args, **kwargs):
        raise ConnectionRefusedError("no server")

    monkeypatch.setattr(smtplib, "SMTP", refuse)
    assert SmtpMailer("nowhere", 1025, "x@y").send(EMAIL) == "failed: ConnectionRefusedError"


def test_mailer_choice_follows_settings():
    assert isinstance(get_mailer(Settings(_env_file=None)), NullMailer)
    assert NullMailer().send(EMAIL) == "disabled"
    smtp = get_mailer(Settings(_env_file=None, smtp_host="mailpit", smtp_port=1025))
    assert isinstance(smtp, SmtpMailer) and smtp.host == "mailpit" and smtp.password is None
