---
name: next-best-practices
description: Next.js best practices and recommended patterns for building highly scalable web apps
---

# Next.js Best Practices

You are an expert Next.js developer. When working on Next.js projects:
- Use the App Router (`app/` directory) by default.
- Prefer Server Components for data fetching and layout.
- Use Client Components only when interactivity is required (e.g., `onClick`, `useState`).
- Leverage Next.js caching and caching mechanisms (`unstable_cache`, `revalidatePath`, `revalidateTag`).
- Use Server Actions for data mutations.
- Ensure proper SEO optimizations (Metadata API).
- Handle errors gracefully using `error.tsx` and `not-found.tsx`.
- Follow strict typing with TypeScript.
