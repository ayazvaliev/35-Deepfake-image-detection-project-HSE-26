import sqlalchemy as sa
from alembic import op

revision = "20261219_0002"
down_revision = "20261219_0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("predictions", sa.Column("note", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("predictions", "note")
