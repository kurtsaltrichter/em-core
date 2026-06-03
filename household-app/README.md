# Household Inventory & Coordinated Shopping

A discipline tool, not a store. It exists to stop double buying, stop guessing,
and stop impulse spending for a two-person household sharing one inventory.

**The one principle:** the only things that ever appear on a shopping list are
items a person has explicitly flagged **Out**. No suggestions, no "you might
also like," no timers, no "coming due," no resurfacing. If it isn't flagged, it
doesn't get bought.

## Stack

- React + Vite + TypeScript
- Tailwind CSS (large tap targets, one-handed use)
- Supabase — Postgres, magic-link Auth, Realtime sync, Row Level Security
- PWA — installable to the iPhone home screen, standalone full-screen, offline
  app shell (data stays online-first via Supabase)
- Deploy: front end on Vercel, Supabase hosted

## How it works

Every item belongs to exactly one store and has a binary state: **In stock** or
**Out**. No quantities counted, no "Low" state, no scheduling. Each item carries
a default buy quantity and optional unit; flagging it Out puts e.g.
"Eggs x2 cartons" on that store's list.

- **Staple** — rebought whenever it runs out. After purchase it returns to In
  stock so it can be flagged again next time.
- **One-off** — bought once; archived forever after purchase.

### Screens

- **Shop** (default landing) — items flagged Out, grouped by store, with a big
  check-off and "Clear all purchased" per store.
- **Inventory** — every active item, searchable, with an In stock / Out toggle
  and a marker showing who flagged each one.
- **Add** — quick-add form plus a bulk-paste textarea for the initial seed.
- **Settings** — members + invite code, and store management.

## Setup

### 1. Supabase

1. Create a project at [supabase.com](https://supabase.com).
2. In the SQL editor, run [`supabase/schema.sql`](supabase/schema.sql). This
   creates the tables, RLS policies, the `create_household` / `join_household`
   RPCs, and enables Realtime.
3. Under **Authentication → Providers → Email**, ensure email (magic link) is
   enabled. Add your deployed URL to **Authentication → URL Configuration →
   Redirect URLs**.

### 2. Front end

```bash
cd household-app
cp .env.example .env        # fill in VITE_SUPABASE_URL and VITE_SUPABASE_ANON_KEY
npm install
npm run dev                 # http://localhost:5173
```

### 3. Deploy (Vercel)

Point Vercel at this repo with **Root Directory = `household-app`**. Set the two
`VITE_SUPABASE_*` environment variables. Framework preset: Vite. The included
`vercel.json` handles SPA routing.

### Icons

App icons are generated (no external assets):

```bash
python3 scripts/make_icons.py   # needs Pillow: pip install pillow
```

## Bulk-paste format

One item per line — only the name is required:

```
Eggs, Costco, 2, cartons
Feta, Whole Foods
Shampoo, Target, 1, bottle
Baby jacket, Target (one off)
```

Fields are `Name, Store, Qty, Unit`. Unknown store names are reported rather
than silently misfiled. A trailing `(one off)` marks a one-off.

## What this app deliberately does NOT do

- No prices, money, or spend totals (the schema leaves room to add a price
  column later without restructuring — but v1 has none).
- No recommendations, upsells, or impulse prompts anywhere.
- No timers, schedules, "coming due," or automatic resurfacing.
- No quantity tracking and no "Low" state — binary stock only.
