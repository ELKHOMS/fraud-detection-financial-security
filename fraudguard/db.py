"""SQLite/PostgreSQL storage for scored transactions and the alert review queue."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    func,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

ALERT_STATUSES = ("open", "escalated", "confirmed_fraud", "false_positive")
ALLOWED_MOVES = {
    "open": {"escalated", "confirmed_fraud", "false_positive"},
    "escalated": {"confirmed_fraud", "false_positive"},
    "confirmed_fraud": set(),
    "false_positive": {"open"},  # can be reopened
}


def _now():
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class ScoringBatch(Base):
    __tablename__ = "scoring_batches"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source: Mapped[str] = mapped_column(String(255))
    model_name: Mapped[str] = mapped_column(String(64))
    threshold: Mapped[float] = mapped_column(Float)
    n_rows: Mapped[int] = mapped_column(Integer)
    n_alerts: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    transactions: Mapped[list[ScoredTransaction]] = relationship(back_populates="batch", cascade="all, delete-orphan")


class ScoredTransaction(Base):
    __tablename__ = "scored_transactions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    batch_id: Mapped[int] = mapped_column(ForeignKey("scoring_batches.id"), index=True)
    tx_ref: Mapped[str] = mapped_column(String(64), index=True)
    time_s: Mapped[float] = mapped_column(Float)
    amount: Mapped[float] = mapped_column(Float)
    model_score: Mapped[float] = mapped_column(Float)
    anomaly_pct: Mapped[float] = mapped_column(Float)
    risk_score: Mapped[float] = mapped_column(Float, index=True)
    risk_band: Mapped[str] = mapped_column(String(16), index=True)
    is_alert: Mapped[bool] = mapped_column(Boolean, index=True)
    true_label: Mapped[int | None] = mapped_column(Integer, nullable=True)
    batch: Mapped[ScoringBatch] = relationship(back_populates="transactions")
    alert: Mapped[Alert | None] = relationship(back_populates="transaction", uselist=False)


class Alert(Base):
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    transaction_id: Mapped[int] = mapped_column(ForeignKey("scored_transactions.id"), unique=True)
    reasons: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), default="open", index=True)
    analyst_note: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)
    transaction: Mapped[ScoredTransaction] = relationship(back_populates="alert")


def make_session_factory(url: str):
    engine = create_engine(url, future=True)
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)


def save_scored(session: Session, scored: pd.DataFrame, source: str, model_name: str, threshold: float) -> ScoringBatch:
    batch = ScoringBatch(
        source=source[:255], model_name=model_name, threshold=threshold,
        n_rows=len(scored), n_alerts=int(scored["is_alert"].sum()),
    )
    session.add(batch)
    has_label = "Class" in scored.columns
    for row in scored.itertuples(index=False):
        tx = ScoredTransaction(
            batch=batch, tx_ref=str(row.tx_id), time_s=float(row.Time), amount=float(row.Amount),
            model_score=float(row.model_score), anomaly_pct=float(row.anomaly_pct),
            risk_score=float(row.risk_score), risk_band=row.risk_band, is_alert=bool(row.is_alert),
            true_label=int(row.Class) if has_label else None,
        )
        session.add(tx)
        if row.is_alert:
            session.add(Alert(transaction=tx, reasons=row.reasons or "Flagged"))
    session.commit()
    return batch


def list_alerts(session: Session, status: str | None = None, limit: int = 500) -> pd.DataFrame:
    stmt = (
        select(
            Alert.id, Alert.status, Alert.reasons, Alert.analyst_note, Alert.updated_at,
            ScoredTransaction.tx_ref, ScoredTransaction.amount, ScoredTransaction.risk_score,
            ScoredTransaction.risk_band, ScoredTransaction.true_label,
        )
        .join(ScoredTransaction)
        .order_by(ScoredTransaction.risk_score.desc())
        .limit(limit)
    )
    if status:
        if status not in ALERT_STATUSES:
            raise ValueError(f"Unknown status '{status}'")
        stmt = stmt.where(Alert.status == status)
    return pd.DataFrame(session.execute(stmt).all(), columns=[
        "alert_id", "status", "reasons", "analyst_note", "updated_at",
        "tx_ref", "amount", "risk_score", "risk_band", "true_label",
    ])


def update_alert(session: Session, alert_id: int, status: str, note: str = "") -> Alert:
    alert = session.get(Alert, alert_id)
    if alert is None:
        raise LookupError(f"Alert {alert_id} not found")
    if status not in ALERT_STATUSES:
        raise ValueError(f"Unknown status '{status}'")
    if status != alert.status and status not in ALLOWED_MOVES[alert.status]:
        raise ValueError(f"Cannot move an alert from '{alert.status}' to '{status}'")
    alert.status = status
    if note:
        alert.analyst_note = note.strip()[:2000]
    alert.updated_at = _now()
    session.commit()
    return alert


def alert_summary(session: Session) -> dict:
    rows = session.execute(select(Alert.status, func.count()).group_by(Alert.status)).all()
    counts = {s: 0 for s in ALERT_STATUSES}
    counts.update({s: int(n) for s, n in rows})
    reviewed = counts["confirmed_fraud"] + counts["false_positive"]
    counts["review_precision"] = counts["confirmed_fraud"] / reviewed if reviewed else None
    return counts
