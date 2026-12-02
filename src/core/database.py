from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, Integer, JSON, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from src.core.config import settings

#Crea engine e connessione. 
engine = create_engine(settings.database_url, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True) #ID autoincrementale per predictions
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True
    )
    unit_id: Mapped[str] = mapped_column(String(64), default="unknown", index=True)
    features: Mapped[dict] = mapped_column(JSON, nullable=False)
    #RUL risultanti dai modelli
    champion_rul: Mapped[float] = mapped_column(Float, nullable=False)
    challenger_rul: Mapped[float] = mapped_column(Float, nullable=False)
    rul_delta: Mapped[float] = mapped_column(Float, nullable=False)
    #Latenze dei modelli
    champion_latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    challenger_latency_ms: Mapped[float] = mapped_column(Float, nullable=False)

#Crea tablelle se non esistono
def init_db() -> None:
    Base.metadata.create_all(bind=engine)


#Come dipendenza di FastAPI
def get_db():
    db = SessionLocal()
    try:
        yield db  #Garantisce che sessione sia sempre aperta all'inizio di richiesta http e chiusa anche se con eccezioni sollevate
    finally:
        db.close()