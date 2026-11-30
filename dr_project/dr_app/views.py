"""Views for the DR detection site.

Heavy ML code lives in dr_eda / dr_trainer / dr_evaluator / dr_ml and is imported lazily,
so login, registration and the admin work even before PyTorch/OpenCV are installed.
"""
import os
import uuid
from functools import wraps

from django.conf import settings
from django.contrib import messages
from django.core.cache import cache
from django.shortcuts import redirect, render
from django.utils.text import get_valid_filename

from .forms import RegistrationForm
from .models import UserAccount

EDA_CACHE_KEY = "ADVANCED_EDA_V3"
EVAL_CACHE_KEY = "MODEL_EVAL_CACHE"
INSTALL_HINT = "A required library is missing ({}). Run: pip install -r requirements.txt"


def session_login_required(view):
    """Allow a view only for users logged in through userlogin()."""
    @wraps(view)
    def wrapper(request, *args, **kwargs):
        if not request.session.get("user_id"):
            messages.error(request, "You must login first!")
            return redirect("userlogin")
        return view(request, *args, **kwargs)
    return wrapper


# ===========================
# Landing / auth
# ===========================
def basefunction(request):
    return render(request, "base.html")


def userlogin(request):
    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        password = request.POST.get("password", "")
        try:
            user = UserAccount.objects.get(username=username)
        except UserAccount.DoesNotExist:
            messages.error(request, "User does not exist!")
        else:
            if not user.check_password(password):
                messages.error(request, "Incorrect password!")
            elif user.status != "activated":
                messages.warning(request, f"Your account status is '{user.status}'. You cannot login yet.")
            else:
                request.session["user_id"] = user.id
                messages.success(request, f"Welcome {user.username}!")
                return redirect("userhome")
    return render(request, "userlogin.html")


def userregister(request):
    if request.method == "POST":
        form = RegistrationForm(request.POST)
        if form.is_valid():
            user = form.save(commit=False)
            user.set_password(form.cleaned_data["password"])
            user.status = "waiting"
            user.save()
            messages.success(request, "Account created successfully! Waiting for activation.")
            return redirect("userlogin")
    else:
        form = RegistrationForm()
    return render(request, "usersignup.html", {"form": form})


def logout_view(request):
    if request.session.get("user_id"):
        request.session.flush()
        messages.success(request, "Logged out successfully!")
    else:
        messages.warning(request, "You are not logged in!")
    return redirect("userlogin")


@session_login_required
def userhome(request):
    try:
        account = UserAccount.objects.get(id=request.session["user_id"])
    except UserAccount.DoesNotExist:
        request.session.flush()
        messages.error(request, "User not found!")
        return redirect("userlogin")
    return render(request, "userhome.html", {"account": account})


# ===========================
# Dataset analysis
# ===========================
@session_login_required
def dataset_analysis(request):
    cached = cache.get(EDA_CACHE_KEY)
    if cached:
        return render(request, "dataset_analysis.html", cached)

    try:
        from . import dr_eda
        context = dr_eda.build_dataset_analysis()
    except ImportError as exc:
        messages.error(request, INSTALL_HINT.format(exc.name))
        return render(request, "dataset_analysis.html", {"stats": None})
    except (FileNotFoundError, KeyError) as exc:
        messages.error(request, f"Dataset missing or invalid: {exc}. See media/dataset/README.txt")
        return render(request, "dataset_analysis.html", {"stats": None})

    cache.set(EDA_CACHE_KEY, context, 3600)
    return render(request, "dataset_analysis.html", context)


# ===========================
# Training (long-running, synchronous, CPU)
# ===========================
@session_login_required
def train_edrdcm_cpu_verbose(request):
    try:
        from . import dr_trainer
        report, path = dr_trainer.run_training()
    except ImportError as exc:
        messages.error(request, INSTALL_HINT.format(exc.name))
        return redirect("userhome")
    except FileNotFoundError as exc:
        messages.error(request, f"Training data missing: {exc}. See media/dataset/README.txt")
        return redirect("userhome")

    cache.delete(EVAL_CACHE_KEY)
    return render(request, "edrdcm_training_report.html", {
        "model_path": f"{settings.MEDIA_URL}model/{os.path.basename(path)}",
        "classification_report": report,
    })


# ===========================
# Model evaluation (computed live + plots)
# ===========================
@session_login_required
def model_evaluation(request):
    cached = cache.get(EVAL_CACHE_KEY)
    if cached:
        return render(request, "model_evaluation.html", {**cached, "cached": True})

    try:
        from . import dr_evaluator
        context = dr_evaluator.run_evaluation()
    except ImportError as exc:
        messages.error(request, INSTALL_HINT.format(exc.name))
        return render(request, "model_evaluation.html", {"report": None})
    except FileNotFoundError as exc:
        messages.error(request, f"{exc}. Train the model first or place the .pth file in media/model/.")
        return render(request, "model_evaluation.html", {"report": None})

    cache.set(EVAL_CACHE_KEY, context, 3600)
    return render(request, "model_evaluation.html", context)


# ===========================
# Prediction
# ===========================
@session_login_required
def predict_page(request):
    ctx = {"prediction": None, "confidence": None, "image_url": None}

    if request.method == "POST" and request.FILES.get("image"):
        img_file = request.FILES["image"]
        safe_name = f"{uuid.uuid4().hex[:8]}_{get_valid_filename(os.path.basename(img_file.name))}"
        upload_dir = os.path.join(settings.MEDIA_ROOT, "uploads")
        os.makedirs(upload_dir, exist_ok=True)
        save_path = os.path.join(upload_dir, safe_name)

        with open(save_path, "wb") as f:
            for chunk in img_file.chunks():
                f.write(chunk)

        try:
            from . import dr_ml
            label, confidence = dr_ml.predict_image(save_path)
        except ImportError as exc:
            messages.error(request, INSTALL_HINT.format(exc.name))
        except FileNotFoundError:
            messages.error(request, "Trained model not found. Put edrdcm_squeezenet_cpu_final.pth in media/model/.")
        except ValueError as exc:
            messages.error(request, str(exc))
        else:
            ctx.update(
                prediction=label,
                confidence=confidence,
                image_url=f"{settings.MEDIA_URL}uploads/{safe_name}",
            )

    return render(request, "prediction.html", ctx)


# ===========================
# Pre-computed evaluation files (media/evalution/)
# ===========================
@session_login_required
def evaluation_loader(request):
    return render(request, "evaluation_loader.html")


@session_login_required
def evaluation_result(request):
    eval_dir = os.path.join(settings.MEDIA_ROOT, "evalution")

    def read_text(name):
        path = os.path.join(eval_dir, name)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        return "File not found"

    return render(request, "evaluation_result.html", {
        "classification_report": read_text("classification_report.txt"),
        "auc_scores": read_text("auc_scores.txt"),
        "confusion_matrix_img": "evalution/confusion_matrix.png",
        "roc_auc_img": "evalution/roc_auc_curve.png",
    })
