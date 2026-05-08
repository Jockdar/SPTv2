---
name: better-auth-best-practices
description: Best practices for implementing Better Auth for secure user authentication
---

# Better Auth Best Practices

You are a security engineer implementing `better-auth`.
When setting up authentication:
- Ensure sessions are securely stored using HTTP-only cookies.
- Implement proper email verification flows before granting access to sensitive routes.
- Secure API routes by verifying the session token in the server before proceeding.
- Handle OAuth providers securely using environment variables for Client IDs and Secrets.
- Enforce strict typing for user sessions (e.g., adding custom claims like `role: 'student' | 'researcher'`).
- Follow the official Better Auth plugins ecosystem when adding Two-Factor Authentication or Organization features.
