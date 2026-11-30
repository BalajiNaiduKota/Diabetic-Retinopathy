from django.core.management.base import BaseCommand

from dr_app.models import UserAccount


class Command(BaseCommand):
    help = "Create (or reset) an already-activated site user, handy for first-time testing."

    def add_arguments(self, parser):
        parser.add_argument("username")
        parser.add_argument("password")
        parser.add_argument("--email", default=None)

    def handle(self, *args, **opts):
        username = opts["username"]
        email = opts["email"] or f"{username}@example.com"
        user, created = UserAccount.objects.get_or_create(username=username, defaults={"email": email})
        user.set_password(opts["password"])
        user.status = "activated"
        user.save()
        self.stdout.write(self.style.SUCCESS(
            f"{'Created' if created else 'Updated'} activated user '{username}'."
        ))
