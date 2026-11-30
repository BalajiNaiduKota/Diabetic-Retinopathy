from django.contrib import admin

from .models import UserAccount


@admin.register(UserAccount)
class UserAccountAdmin(admin.ModelAdmin):
    list_display = ("username", "email", "status", "created_at")
    list_filter = ("status",)
    search_fields = ("username", "email")
    actions = ["activate_users", "block_users"]

    @admin.action(description="Activate selected users")
    def activate_users(self, request, queryset):
        self.message_user(request, f"{queryset.update(status='activated')} user(s) activated.")

    @admin.action(description="Block selected users")
    def block_users(self, request, queryset):
        self.message_user(request, f"{queryset.update(status='blocked')} user(s) blocked.")
