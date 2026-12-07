"""Sending e-mails to the administrator over SMTP.

Locally the SMTP server is Mailpit (a container that catches every e-mail and shows it at
http://localhost:8025), so no real mailbox or password is needed. Any SMTP server works by setting
SMTP_HOST / SMTP_PORT (and SMTP_USER / SMTP_PASSWORD / SMTP_STARTTLS for a real one)."""
from __future__ import annotations

import logging
import smtplib
from dataclasses import dataclass, field
from email.message import EmailMessage

from parkwise.config import Settings

log = logging.getLogger(__name__)


@dataclass
class Email:
    to: str
    subject: str
    text: str
    html: str


class Mailer:
    def send(self, email: Email) -> str:
        """Send and return a status for the records: 'sent', 'disabled' or 'failed: ...'. Never raises."""
        raise NotImplementedError


class NullMailer(Mailer):
    """No SMTP server configured: requests still reach the admin page and the admin API."""

    def send(self, email: Email) -> str:
        log.info("E-mail disabled (SMTP_HOST not set): %s", email.subject)
        return "disabled"


@dataclass
class SmtpMailer(Mailer):
    host: str
    port: int
    sender: str
    user: str | None = None
    password: str | None = field(default=None, repr=False)
    starttls: bool = False
    timeout_s: float = 10

    def send(self, email: Email) -> str:
        msg = EmailMessage()
        msg["From"], msg["To"], msg["Subject"] = self.sender, email.to, email.subject
        msg.set_content(email.text)
        msg.add_alternative(email.html, subtype="html")
        try:
            with smtplib.SMTP(self.host, self.port, timeout=self.timeout_s) as smtp:
                if self.starttls:
                    smtp.starttls()
                if self.user and self.password:
                    smtp.login(self.user, self.password)
                smtp.send_message(msg)
        except (OSError, smtplib.SMTPException) as exc:
            log.error("Sending e-mail failed: %s: %s", type(exc).__name__, exc)
            return f"failed: {type(exc).__name__}"
        log.info("E-mail sent to the administrator: %s", email.subject)
        return "sent"


def get_mailer(settings: Settings) -> Mailer:
    if not settings.smtp_host:
        return NullMailer()
    return SmtpMailer(settings.smtp_host, settings.smtp_port, settings.mail_from, settings.smtp_user,
                      settings.smtp_password.get_secret_value() if settings.smtp_password else None,
                      settings.smtp_starttls)
