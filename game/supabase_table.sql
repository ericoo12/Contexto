-- Kör i Supabase: SQL Editor -> New query -> Run
create table if not exists public.playtest_log (
  id          bigint generated always as identity primary key,
  created_at  timestamptz not null default now(),
  session_id  text not null,
  condition   int  not null,
  timestamp   text,
  round       int,
  block       int,
  word_set    text,
  model       text,
  target      text,
  n_guesses   int,
  solved      int,
  best_rank   int,
  difficulty  int,
  guesses     text
);

alter table public.playtest_log enable row level security;

-- Appen (anon-nyckeln) får lägga till rader och läsa session_id för villkorsrotationen.
-- Den får inte ändra eller radera något.
create policy "anon insert" on public.playtest_log for insert to anon with check (true);
create policy "anon read"   on public.playtest_log for select to anon using (true);
