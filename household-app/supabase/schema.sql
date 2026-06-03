-- ============================================================================
-- Household Inventory & Coordinated Shopping — Postgres schema (Supabase)
-- ============================================================================
-- Run this in the Supabase SQL editor on a fresh project. It creates the
-- tables, Row Level Security policies (a household only ever sees its own
-- rows), the create/join RPCs, and enables Realtime on the synced tables.
--
-- Design notes that enforce the product's one principle:
--   * Items only reach a shopping list via on_list = true, which is only ever
--     set when a human flags an item Out. There are no triggers, schedules, or
--     recommendation paths that can put an item on a list.
--   * A price column is intentionally omitted; it can be added later without
--     restructuring anything here.
-- ============================================================================

create extension if not exists pgcrypto;

-- ---------------------------------------------------------------------------
-- Tables
-- ---------------------------------------------------------------------------

create table if not exists public.households (
  id          uuid primary key default gen_random_uuid(),
  name        text not null,
  invite_code text unique not null,
  created_at  timestamptz not null default now()
);

create table if not exists public.household_members (
  household_id uuid not null references public.households(id) on delete cascade,
  user_id      uuid not null references auth.users(id) on delete cascade,
  display_name text not null,
  created_at   timestamptz not null default now(),
  primary key (household_id, user_id)
);

create table if not exists public.stores (
  id           uuid primary key default gen_random_uuid(),
  household_id uuid not null references public.households(id) on delete cascade,
  name         text not null,
  sort_order   int not null default 0,
  created_at   timestamptz not null default now()
);

create table if not exists public.items (
  id           uuid primary key default gen_random_uuid(),
  household_id uuid not null references public.households(id) on delete cascade,
  name         text not null,
  store_id     uuid not null references public.stores(id) on delete cascade,
  default_qty  int not null default 1,
  unit         text,
  is_one_off   boolean not null default false,
  status       text not null default 'stocked' check (status in ('stocked','out')),
  on_list      boolean not null default false,
  flagged_by   uuid references auth.users(id),
  flagged_at   timestamptz,
  archived     boolean not null default false,
  created_at   timestamptz not null default now(),
  updated_at   timestamptz not null default now()
);

create index if not exists items_household_idx on public.items (household_id);
create index if not exists items_on_list_idx on public.items (household_id, on_list) where on_list = true;
create index if not exists stores_household_idx on public.stores (household_id);

-- ---------------------------------------------------------------------------
-- Helper: the set of household ids the current user belongs to.
-- SECURITY DEFINER so it bypasses RLS and avoids recursive policy evaluation.
-- ---------------------------------------------------------------------------

create or replace function public.user_household_ids()
returns setof uuid
language sql
stable
security definer
set search_path = public
as $$
  select household_id from public.household_members where user_id = auth.uid()
$$;

-- ---------------------------------------------------------------------------
-- Row Level Security
-- ---------------------------------------------------------------------------

alter table public.households        enable row level security;
alter table public.household_members enable row level security;
alter table public.stores            enable row level security;
alter table public.items             enable row level security;

-- households: visible/editable only to members.
drop policy if exists households_select on public.households;
create policy households_select on public.households
  for select using (id in (select public.user_household_ids()));

drop policy if exists households_update on public.households;
create policy households_update on public.households
  for update using (id in (select public.user_household_ids()));

-- household_members: a user can see fellow members of their households, and
-- may remove their own membership.
drop policy if exists members_select on public.household_members;
create policy members_select on public.household_members
  for select using (household_id in (select public.user_household_ids()));

drop policy if exists members_delete on public.household_members;
create policy members_delete on public.household_members
  for delete using (user_id = auth.uid());

-- stores: full access within the user's households.
drop policy if exists stores_all on public.stores;
create policy stores_all on public.stores
  for all
  using (household_id in (select public.user_household_ids()))
  with check (household_id in (select public.user_household_ids()));

-- items: full access within the user's households.
drop policy if exists items_all on public.items;
create policy items_all on public.items
  for all
  using (household_id in (select public.user_household_ids()))
  with check (household_id in (select public.user_household_ids()));

-- ---------------------------------------------------------------------------
-- RPC: create a household (seeds invite code, default stores, membership).
-- SECURITY DEFINER so the very first insert succeeds before membership exists.
-- ---------------------------------------------------------------------------

create or replace function public.create_household(p_name text, p_display_name text)
returns public.households
language plpgsql
security definer
set search_path = public
as $$
declare
  v_uid   uuid := auth.uid();
  v_code  text;
  v_house public.households;
begin
  if v_uid is null then
    raise exception 'Not authenticated';
  end if;

  -- Generate a unique 6-character uppercase alphanumeric invite code.
  loop
    v_code := upper(substr(translate(encode(gen_random_bytes(8), 'base64'), '+/=', 'XYZ'), 1, 6));
    exit when not exists (select 1 from public.households where invite_code = v_code);
  end loop;

  insert into public.households (name, invite_code)
  values (coalesce(nullif(trim(p_name), ''), 'Our Home'), v_code)
  returning * into v_house;

  insert into public.household_members (household_id, user_id, display_name)
  values (v_house.id, v_uid, coalesce(nullif(trim(p_display_name), ''), 'Me'));

  -- Seed the three default stores.
  insert into public.stores (household_id, name, sort_order) values
    (v_house.id, 'Costco', 0),
    (v_house.id, 'Target', 1),
    (v_house.id, 'Whole Foods', 2);

  return v_house;
end;
$$;

-- ---------------------------------------------------------------------------
-- RPC: join a household by invite code.
-- ---------------------------------------------------------------------------

create or replace function public.join_household(p_code text, p_display_name text)
returns public.households
language plpgsql
security definer
set search_path = public
as $$
declare
  v_uid   uuid := auth.uid();
  v_house public.households;
begin
  if v_uid is null then
    raise exception 'Not authenticated';
  end if;

  select * into v_house
  from public.households
  where invite_code = upper(trim(p_code));

  if v_house.id is null then
    raise exception 'Invalid invite code';
  end if;

  insert into public.household_members (household_id, user_id, display_name)
  values (v_house.id, v_uid, coalesce(nullif(trim(p_display_name), ''), 'Me'))
  on conflict (household_id, user_id) do update
    set display_name = excluded.display_name;

  return v_house;
end;
$$;

grant execute on function public.create_household(text, text) to authenticated;
grant execute on function public.join_household(text, text) to authenticated;
grant execute on function public.user_household_ids() to authenticated;

-- ---------------------------------------------------------------------------
-- Realtime: both phones stay in sync on item (and store) changes.
-- ---------------------------------------------------------------------------

alter table public.items  replica identity full;
alter table public.stores replica identity full;

do $$
begin
  if not exists (
    select 1 from pg_publication_tables
    where pubname = 'supabase_realtime' and schemaname = 'public' and tablename = 'items'
  ) then
    alter publication supabase_realtime add table public.items;
  end if;
  if not exists (
    select 1 from pg_publication_tables
    where pubname = 'supabase_realtime' and schemaname = 'public' and tablename = 'stores'
  ) then
    alter publication supabase_realtime add table public.stores;
  end if;
end $$;
