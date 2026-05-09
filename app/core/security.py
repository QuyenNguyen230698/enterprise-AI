import jwt
from fastapi import HTTPException, Security, status, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import os
from dotenv import load_dotenv

load_dotenv()

# Support both JWT_SECRET_KEY (knowledge service) and JWT_SECRET (backend) env var names
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY") or os.getenv("JWT_SECRET", "your_shared_jwt_secret_key_here")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")

ROLE_SUPER_ADMIN = "2000000001"
ROLE_ADMIN       = "2000000002"
ROLE_MEMBER      = "2000000003"

security = HTTPBearer(auto_error=False)

def get_current_user(request: Request, credentials: HTTPAuthorizationCredentials = Security(security)):
    # Support token in query for SSE
    token = request.query_params.get("token")
    if not token:
        if credentials:
            token = credentials.credentials
        else:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="No token provided. Please log in first.",
                headers={"WWW-Authenticate": "Bearer"},
            )
            
    try:
        decoded = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        
        user_info = {
            "user": decoded,
            "tenant_id": decoded.get("tenant_id"),
            "role_id": decoded.get("role_id"),
            "permission_ids": decoded.get("permission_ids", []),
            "permissions": decoded.get("permissions", {}),
            "isSuperAdmin": decoded.get("role_id") == ROLE_SUPER_ADMIN,
            "isAdmin": decoded.get("role_id") == ROLE_ADMIN,
            "isMember": decoded.get("role_id") == ROLE_MEMBER,
        }
        return user_info
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

def get_current_user_optional(request: Request, credentials: HTTPAuthorizationCredentials = Security(security)):
    try:
        token = request.query_params.get("token")
        if not token and credentials:
            token = credentials.credentials
        
        if not token:
            return None
            
        decoded = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        return {
            "user": decoded,
            "tenant_id": decoded.get("tenant_id"),
            "role_id": decoded.get("role_id"),
            "isSuperAdmin": decoded.get("role_id") == ROLE_SUPER_ADMIN,
            "isAdmin": decoded.get("role_id") == ROLE_ADMIN,
        }
    except:
        return None

def require_permission(permission_name: str):
    def dependency(user_info: dict = Security(get_current_user)):
        if user_info.get("isSuperAdmin"):
            return user_info
            
        perms = user_info.get("permissions", {})
        # Case insensitive key search
        perm_key = next((k for k in perms.keys() if k.lower() == permission_name.lower()), None)
        
        if perm_key and "view" in perms.get(perm_key, []):
            return user_info
            
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Bạn không có quyền truy cập '{permission_name}'."
        )
    return dependency

def require_super_admin(user_info: dict = Security(get_current_user)):
    if user_info.get("isSuperAdmin"):
        return user_info
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Chỉ superAdmin mới có quyền thực hiện thao tác này."
    )

def require_admin(user_info: dict = Security(get_current_user)):
    if user_info.get("isSuperAdmin") or user_info.get("isAdmin"):
        return user_info
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Yêu cầu quyền admin trở lên."
    )

