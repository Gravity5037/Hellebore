plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("com.chaquo.python")
}

val syncHelleboreCore by tasks.registering(Sync::class) {
    from(rootProject.file("../core"))
    include("**/*.py")
    exclude("**/__pycache__/**")
    into(layout.projectDirectory.dir("src/main/python/core"))
}

val syncHelleboreGui by tasks.registering(Sync::class) {
    from(rootProject.file("../gui"))
    into(layout.projectDirectory.dir("src/main/assets/gui"))
}

tasks.named("preBuild") {
    dependsOn(syncHelleboreCore, syncHelleboreGui)
}

tasks.matching { it.name.contains("Python") || it.name.contains("Assets") }.configureEach {
    dependsOn(syncHelleboreCore, syncHelleboreGui)
}

android {
    namespace = "com.hellebore.app"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.hellebore.app"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

chaquopy {
    defaultConfig {
        version = "3.13"
        pip {
            install("websockets")
        }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
}
