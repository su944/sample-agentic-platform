import jwt
from jwt.exceptions import PyJWKClientError, InvalidKeyError
import os
import logging
from typing import Any, Optional
from abc import ABC, abstractmethod
from fastapi import HTTPException
logger = logging.getLogger(__name__)

REGION = os.getenv('AWS_DEFAULT_REGION')
USER_POOL_ID = os.getenv('COGNITO_USER_POOL_ID')

class TokenVerifier(ABC):
    @abstractmethod
    def validate_token(self, token: str) -> Optional[Any]:
        pass

class CognitoTokenVerifier(TokenVerifier):
    def __init__(self, require_access_token: bool = False):
        '''
        Initialize the CognitoTokenVerifier

        PyJWKCLient automatically caches the JWKS set.
        '''
        self.issuer = f'https://cognito-idp.{REGION}.amazonaws.com/{USER_POOL_ID}'
        self.jwks_url = f'{self.issuer}/.well-known/jwks.json'
        self.require_access_token = require_access_token
        self.issuer_configured = bool(REGION and USER_POOL_ID)
        self.jwks_client = jwt.PyJWKClient(self.jwks_url)

    def validate_token(self, token) -> Optional[Any]:
        if self.require_access_token and not self.issuer_configured:
            raise HTTPException(status_code=503, detail="Cognito tenant authentication is not configured")
        try:
            # PyJWKClient automatically fetches the key matching the token's kid
            signing_key = self.jwks_client.get_signing_key_from_jwt(token)
            
            # Use the signing key to decode and validate the token
            payload = jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256"],  # Specify the algorithms you expect
                issuer=self.issuer if self.require_access_token else None,
                options={
                    "verify_aud": False,  # Client ID is checked by CognitoTokenAuthConverter.
                    "require": ["exp", "iss", "token_use", "client_id"] if self.require_access_token else [],
                },
            )
            if self.require_access_token and payload["token_use"] != "access":
                raise HTTPException(status_code=401, detail="Cognito access token required")
            return payload
        except PyJWKClientError as e:
            # Handle JWKS client errors (e.g., key not found)
            logger.warning("Cognito signing key unavailable", extra={"error_type": type(e).__name__})
            raise HTTPException(status_code=401, detail="Invalid authentication token")
        except InvalidKeyError as e:
            # Handle key validation errors
            logger.warning("Invalid Cognito signing key", extra={"error_type": type(e).__name__})
            raise HTTPException(status_code=401, detail="Invalid token signature")
        except jwt.PyJWTError as e:
            # Handle general JWT errors
            logger.warning("Cognito token validation failed", extra={"error_type": type(e).__name__})
            raise HTTPException(status_code=401, detail="Invalid authentication token")
