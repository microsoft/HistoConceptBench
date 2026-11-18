# Sync all dependencies
sync_all:
    uv sync --all-groups

# Run type checking
@types:
    uv run --locked --group quality -- pyright

# Run linting with ruff (fix in place)
lint:
    uv run --locked --group quality -- ruff check --fix

# Run linting with ruff (diff only)
lint_diff *PATHS:
    uv run --locked --group quality -- ruff check --diff {{PATHS}}

# Run formatter
format:
    uv run --locked --group quality -- ruff format

# Run formatter diff
format_diff *PATHS:
    uv run --locked --group quality -- ruff format --diff {{PATHS}}

# Run format + lint + types
check:
    just format_diff
    just lint_diff
    just types

# Update environment and install pre-commit hooks
@env:
    mise install
    mise exec -- lefthook install
    mise exec -- uv sync --all-groups
