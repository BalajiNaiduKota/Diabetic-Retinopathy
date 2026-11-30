from django.urls import path

from . import views

urlpatterns = [
    path("", views.basefunction, name="base"),
    path("login/", views.userlogin, name="userlogin"),
    path("register/", views.userregister, name="userregister"),
    path("logout/", views.logout_view, name="logout"),
    path("home/", views.userhome, name="userhome"),
    path("dataset-analysis/", views.dataset_analysis, name="dataset_analysis"),
    path("train/", views.train_edrdcm_cpu_verbose, name="train_model"),
    path("model-evaluation/", views.model_evaluation, name="model_evaluation"),
    path("predict/", views.predict_page, name="predict"),
    path("evaluation/", views.evaluation_loader, name="evaluation_loader"),
    path("evaluation/result/", views.evaluation_result, name="evaluation_result"),
]
