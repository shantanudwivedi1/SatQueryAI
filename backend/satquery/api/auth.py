"""Sign up, log in, log out and "who am I" (M4.5).

POST /api/auth/register  {name, email, password}  -> 201 + session cookie
POST /api/auth/login     {email, password}        -> 200 + session cookie
POST /api/auth/logout                              -> 204, session deleted, cookie cleared
GET  /api/auth/me                                  -> 200 user, or 401

The session cookie is HttpOnly (page scripts cannot read it) and SameSite=Lax
(browsers do not send it with cross-site form posts). Set SATQUERY_COOKIE_SECURE=1
when the app is served over HTTPS so it is never sent over plain HTTP.
"""

import re
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field, field_validator

from satquery.auth.dependencies import COOKIE_NAME, get_store, require_user
from satquery.auth.store import DuplicateEmailError, User
from satquery.core.config import get_settings

router = APIRouter(prefix="/api/auth")

# Practical check only (no extra package); real proof of ownership would need email
# verification, which is out of scope for M4.5.
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class UserOut(BaseModel):
    id: int
    name: str
    email: str


def _email(value: str) -> str:
    value = value.strip().lower()
    if len(value) > 254 or not _EMAIL.match(value):
        raise ValueError("Enter a valid email address.")
    return value


class RegisterIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    email: str
    # 8+ characters, no composition rules (NIST SP 800-63B); 128 max limits hashing cost.
    password: str = Field(min_length=8, max_length=128)

    _check_email = field_validator("email")(_email)

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Enter your name.")
        return value.strip()


class LoginIn(BaseModel):
    email: str
    password: str = Field(min_length=1, max_length=128)

    _check_email = field_validator("email")(_email)


def _start_session(response: Response, user: User) -> None:
    settings = get_settings()
    token = get_store().create_session(user, settings.session_days)
    response.set_cookie(
        COOKIE_NAME,
        token,
        max_age=settings.session_days * 24 * 3600,
        httponly=True,
        samesite="lax",
        secure=settings.cookie_secure,
        path="/",
    )


@router.post("/register", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def register(body: RegisterIn, response: Response) -> UserOut:
    try:
        user = get_store().create_user(body.name, body.email, body.password)
    except DuplicateEmailError:
        raise HTTPException(status_code=409, detail="An account with this email already exists.")
    _start_session(response, user)
    return UserOut(**user.__dict__)


@router.post("/login", response_model=UserOut)
def login(body: LoginIn, response: Response) -> UserOut:
    user = get_store().authenticate(body.email, body.password)
    if user is None:
        # One message for unknown email and wrong password, so accounts can't be probed.
        raise HTTPException(status_code=401, detail="Incorrect email or password.")
    _start_session(response, user)
    return UserOut(**user.__dict__)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(request: Request, response: Response) -> None:
    token = request.cookies.get(COOKIE_NAME)
    if token:
        get_store().delete_session(token)
    response.delete_cookie(COOKIE_NAME, path="/", httponly=True, samesite="lax")


@router.get("/me", response_model=UserOut)
def me(user: Annotated[User, Depends(require_user)]) -> UserOut:
    return UserOut(**user.__dict__)
