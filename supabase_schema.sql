-- Run this once in the Supabase SQL editor (Project → SQL Editor → New query).
-- The app talks to these tables through the service-role key from the server
-- side (Streamlit), so Row Level Security is enabled with no public policies:
-- the anon key cannot read anything, only the server can.

create table if not exists users (
    id bigint generated always as identity primary key,
    name text not null,
    email text not null unique,
    role text not null check (role in ('student', 'teacher')),
    student_id text,
    password_hash text not null,
    created_at text not null
);

create table if not exists face_embeddings (
    id bigint generated always as identity primary key,
    user_id bigint not null references users(id) on delete cascade,
    embedding jsonb not null,
    created_at text not null
);

create table if not exists subjects (
    id bigint generated always as identity primary key,
    code text not null,
    name text not null,
    teacher_id bigint not null references users(id) on delete cascade,
    join_code text not null unique,
    created_at text not null
);

create table if not exists enrollments (
    id bigint generated always as identity primary key,
    subject_id bigint not null references subjects(id) on delete cascade,
    student_id bigint not null references users(id) on delete cascade,
    created_at text not null,
    unique (subject_id, student_id)
);

create table if not exists sessions (
    id bigint generated always as identity primary key,
    subject_id bigint not null references subjects(id) on delete cascade,
    title text,
    opened_at text not null,
    closed_at text,
    is_open boolean not null default true
);

create table if not exists attendance (
    id bigint generated always as identity primary key,
    session_id bigint not null references sessions(id) on delete cascade,
    student_id bigint not null references users(id) on delete cascade,
    marked_at text not null,
    method text not null,
    match_distance double precision,
    live_score double precision,
    unique (session_id, student_id)
);

create table if not exists attempts (
    id bigint generated always as identity primary key,
    session_id bigint references sessions(id) on delete cascade,
    student_id bigint references users(id) on delete set null,
    at text not null,
    result text not null,
    detail text,
    match_distance double precision,
    live_score double precision
);

create index if not exists idx_face_user on face_embeddings(user_id);
create index if not exists idx_enr_student on enrollments(student_id);
create index if not exists idx_sess_subject on sessions(subject_id);
create index if not exists idx_att_session on attendance(session_id);
create index if not exists idx_att_student on attendance(student_id);

alter table users enable row level security;
alter table face_embeddings enable row level security;
alter table subjects enable row level security;
alter table enrollments enable row level security;
alter table sessions enable row level security;
alter table attendance enable row level security;
alter table attempts enable row level security;
