import secrets
import sys

from sqlalchemy.orm import Session

from db import User, engine

email = sys.argv[1] if len(sys.argv) > 1 else None

with Session(engine) as session:
    user = User(api_key=f"sk-{secrets.token_hex(16)}", email=email)
    session.add(user)
    session.commit()
    print(f"User {user.id}: {user.api_key}")
