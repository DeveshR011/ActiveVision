param(
    [ValidateSet("mvtec", "visa")][string]$Dataset = "mvtec",
    [ValidateSet("audit", "fit-freeze", "collect", "calibrate", "prepare-confirmation")][string]$VisaStage = "audit",
    [string]$VisaPlan = "",
    [string]$VisaFrozen = "",
    [string]$VisaOutput = "",
    [string]$VisaBaselines = "",
    [switch]$AuthorizeCalibration,
    [ValidateSet(4, 5)][int]$VOIVersion = 4,
    [string]$FrozenVOIProtocol = "outputs/mvtec/voi_protocol_v5.json",
    [string]$VOIInput = "outputs/mvtec/unified_action_ledger.csv",
    [string]$ConfirmationSeal = "",
    [switch]$EvaluateConfirmation,
    [string]$RunDirectory = "",
    [int]$ExistingComparePid = 0,
    [int]$TuneTimesteps = 20000,
    [int]$ParetoTimesteps = 30000,
    [switch]$StartTraining,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $RepoRoot
if ($Dataset -eq "visa") {
    if ($EvaluateConfirmation -or $Force) { throw "VisA route does not allow confirmation evaluation or forced overwrite." }
    if (-not $VisaPlan -and $VisaStage -in @("audit", "fit-freeze", "prepare-confirmation")) { throw "VisA requires -VisaPlan" }
    if (-not $VisaFrozen -and $VisaStage -in @("collect", "calibrate")) { throw "VisA requires -VisaFrozen" }
    if (-not $VisaOutput -and $VisaStage -in @("fit-freeze", "calibrate", "prepare-confirmation")) { throw "VisA requires -VisaOutput" }
    $visaArgs = @("-m", "activevision.experiments.voi_joint_lifecycle", $VisaStage)
    switch ($VisaStage) {
        "audit" { $visaArgs = @("-m", "activevision.experiments.visa_workflow", "audit", "--plan", $VisaPlan) }
        "fit-freeze" {
            if ($StartTraining -ne $true) { throw "Fit requires -StartTraining" }
            $visaArgs += @("--plan", $VisaPlan, "--output", $VisaOutput, "--authorize-training")
        }
        "collect" {
            if (-not $AuthorizeCalibration) { throw "Collection requires -AuthorizeCalibration" }
            $visaArgs += @("--frozen", $VisaFrozen, "--authorize-calibration")
        }
        "calibrate" { $visaArgs += @("--frozen", $VisaFrozen, "--output", $VisaOutput) }
        "prepare-confirmation" {
            if (-not $VisaBaselines) { throw "Preparation requires explicit -VisaBaselines" }
            $visaArgs = @("-m", "activevision.experiments.visa_workflow", "prepare-confirmation", "--plan", $VisaPlan, "--baselines", $VisaBaselines, "--output", $VisaOutput)
        }
    }
    & py -3.14 @visaArgs
    if ($LASTEXITCODE -ne 0) { throw "VisA stage failed with exit code $LASTEXITCODE" }
    Write-Host "Research authorization: NOT GRANTED by this stage; inspect its verdict."
    Write-Host "Autonomous deployment: BLOCKED"
    return
}
$OutputDir = Join-Path $RepoRoot "outputs\mvtec"
$RunDir = Join-Path $RepoRoot "outputs\protocol"
if ($RunDirectory) { $RunDir = [IO.Path]::GetFullPath($RunDirectory) }
New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
$StatusPath = Join-Path $RunDir "STATUS.json"

function Write-Status([string]$Stage, [string]$State, [hashtable]$Extra = @{}) {
    $body = @{
        stage = $Stage
        state = $State
        updated_at = (Get-Date).ToString("o")
        process_id = $PID
    }
    foreach ($key in $Extra.Keys) { $body[$key] = $Extra[$key] }
    $temporary = "$StatusPath.tmp"
    $body | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $temporary -Encoding utf8
    Move-Item -Force -LiteralPath $temporary -Destination $StatusPath
}

function Invoke-Logged([string]$Name, [string[]]$Arguments) {
    $log = Join-Path $RunDir "$Name.log"
    Write-Status $Name "running" @{ log = $log }
    # Windows PowerShell 5 wraps any native stderr line in NativeCommandError.
    # Stream both channels to the log, but decide success from the process exit
    # code so library warnings cannot abort a healthy stage.
    $previousErrorAction = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & py -3.14 @Arguments *>&1 | Tee-Object -FilePath $log
        $exitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousErrorAction
    }
    if ($exitCode -ne 0) {
        Write-Status $Name "failed" @{ exit_code = $exitCode; log = $log }
        throw "$Name failed with exit code $exitCode"
    }
    Write-Status $Name "complete" @{ log = $log }
}

function Invoke-UnlessComplete(
    [string]$Name,
    [string]$Marker,
    [string[]]$Arguments
) {
    if (-not $Force -and (Test-Path -LiteralPath $Marker)) {
        Write-Status $Name "skipped_complete" @{ marker = $Marker }
        return
    }
    Invoke-Logged $Name $Arguments
}

try {
    if ($VOIVersion -eq 5) {
        # Separate readiness output preserves the fitted audit/model association.
        Invoke-Logged "voi_v5_readiness" @(
            "-m", "activevision.experiments.train_voi_v5",
            "--frozen-protocol", $FrozenVOIProtocol, "--input", $VOIInput,
            "--output", "outputs/mvtec/voi_model_v5_readiness.json"
        )
        if ($StartTraining -and $EvaluateConfirmation) {
            throw "Fit first, then seal the model, then evaluate confirmation in a separate invocation."
        }
        if ($StartTraining) {
            Invoke-Logged "voi_v5_fit" @(
                "-m", "activevision.experiments.train_voi_v5",
                "--frozen-protocol", $FrozenVOIProtocol, "--input", $VOIInput,
                "--fit", "--authorize-training"
            )
        }
        if ($EvaluateConfirmation) {
            if (-not $ConfirmationSeal) { throw "-EvaluateConfirmation requires -ConfirmationSeal" }
            Invoke-Logged "voi_v5_confirmation_generation" @(
                "-m", "activevision.experiments.confirmation_v5", "generate", "--seal", $ConfirmationSeal
            )
            Invoke-Logged "voi_v5_confirmation_evaluation" @(
                "-m", "activevision.experiments.confirmation_v5", "evaluate", "--seal", $ConfirmationSeal
            )
        }
        Write-Status "voi_v5" "completed_requested_stage" @{
            training_performed = [bool]$StartTraining
            research_training = "PPO_BLOCKED_PENDING_FULL_RESEARCH_GATE"
            autonomous_deployment = "BLOCKED"
        }
        Write-Host "Research training: VOI stage completed; PPO BLOCKED pending full research gate"
        Write-Host "Autonomous deployment: BLOCKED"
        exit 0
    }
    $comparisonMarker = Join-Path $OutputDir "compare_baselines_calibration_v1.json"
    $waitedForComparison = $false
    if ($ExistingComparePid -gt 0 -and (Get-Process -Id $ExistingComparePid -ErrorAction SilentlyContinue)) {
        Write-Status "compare_baselines" "waiting" @{ child_process_id = $ExistingComparePid }
        Wait-Process -Id $ExistingComparePid
        $waitedForComparison = $true
    }
    # Always make one resumable pass after waiting. If the inherited process
    # succeeded this is a cheap integrity pass; if it failed, missing cells are
    # completed rather than trusting a stale marker from an older protocol.
    if ($Force -or $waitedForComparison -or -not (Test-Path -LiteralPath $comparisonMarker)) {
        Invoke-Logged "compare_baselines" @(
            "-m", "activevision.experiments.compare_baselines",
            "--config", "configs/mvtec.yaml"
        )
    }

    Invoke-UnlessComplete "consistency_stochastic" (Join-Path $OutputDir "consistency_calibration_v1_stochastic.json") @(
        "-m", "activevision.experiments.consistency_experiment",
        "--config", "configs/mvtec.yaml", "--restorer", "stochastic"
    )
    Invoke-UnlessComplete "consistency_diffusion" (Join-Path $OutputDir "consistency_calibration_v1_diffusion.json") @(
        "-m", "activevision.experiments.consistency_experiment",
        "--config", "configs/mvtec.yaml", "--restorer", "diffusion"
    )
    Invoke-UnlessComplete "action_ledger" (Join-Path $OutputDir "action_ledger.json") @(
        "-m", "activevision.experiments.action_ledger",
        "--config", "configs/mvtec.yaml"
    )
    Invoke-UnlessComplete "action_ledger_oracle" (Join-Path $OutputDir "action_ledger_summary.json") @(
        "-m", "activevision.experiments.evaluate_action_ledger",
        "--config", "configs/mvtec.yaml"
    )
    Invoke-UnlessComplete "restoration_divergence" (Join-Path $OutputDir "restoration_divergence_diffusion.json") @(
        "-m", "activevision.experiments.restoration_divergence",
        "--config", "configs/mvtec.yaml",
        "--max-images", "24"
    )
    Invoke-UnlessComplete "unified_action_ledger" (Join-Path $OutputDir "unified_action_ledger.json") @(
        "-m", "activevision.experiments.unify_action_ledger",
        "--config", "configs/mvtec.yaml"
    )
    Invoke-UnlessComplete "paired_cascade" (Join-Path $OutputDir "paired_cascade.json") @(
        "-m", "activevision.experiments.paired_cascade",
        "--config", "configs/mvtec.yaml"
    )
    Invoke-UnlessComplete "sequential_oracle" (Join-Path $OutputDir "sequential_oracle.json") @(
        "-m", "activevision.experiments.sequential_oracle",
        "--config", "configs/mvtec.yaml"
    )
    Invoke-UnlessComplete "abstention_splits" (Join-Path $OutputDir "abstention_split_manifest.json") @(
        "-m", "activevision.experiments.split_consistency",
        "--config", "configs/mvtec.yaml"
    )
    Invoke-UnlessComplete "risk_coverage_diffusion" (Join-Path $OutputDir "risk_coverage_diffusion_calibrated.json") @(
        "-m", "activevision.experiments.risk_coverage",
        "--config", "configs/mvtec.yaml",
        "--input", "outputs/mvtec/consistency_test_diffusion.csv",
        "--calibration-input", "outputs/mvtec/consistency_calibration_diffusion.csv",
        "--target-risks", "0.10",
        "--output-prefix", "outputs/mvtec/risk_coverage_diffusion_calibrated"
    )
    Invoke-UnlessComplete "voi_model_audit" (Join-Path $OutputDir "voi_model_audit.json") @(
        "-m", "activevision.experiments.audit_voi_model",
        "--config", "configs/mvtec.yaml"
    )
    Invoke-Logged "freeze_voi_protocol" @(
        "-m", "activevision.experiments.freeze_voi_protocol",
        "--config", "configs/mvtec.yaml"
    )
    Invoke-Logged "artifact_preflight" @(
        "scripts/preflight.py", "--config", "configs/mvtec.yaml", "--artifacts-only"
    )
    Invoke-Logged "pretraining_readiness" @(
        "scripts/pretraining_readiness.py", "--config", "configs/mvtec.yaml"
    )
    if (-not $StartTraining) {
        Write-Status "pretraining" "ready_training_not_started" @{
            readiness = (Join-Path $OutputDir "pretraining_readiness.json")
            next_command = "powershell -ExecutionPolicy Bypass -File scripts/run_pretraining_protocol.ps1 -StartTraining"
        }
        exit 0
    }

    Invoke-Logged "voi_model_fit" @(
        "-m", "activevision.experiments.audit_voi_model",
        "--config", "configs/mvtec.yaml", "--fit", "--authorize-training"
    )
    Invoke-Logged "voi_go_no_go" @(
        "-m", "activevision.experiments.evaluate_voi_gate",
        "--config", "configs/mvtec.yaml", "--report-only"
    )
    $voiGate = Get-Content -Raw -LiteralPath (Join-Path $OutputDir "voi_go_no_go.json") | ConvertFrom-Json
    if (-not $voiGate.ppo_authorized) {
        Write-Status "voi_go_no_go" "blocked" @{
            reason = "Frozen VOI/PPO criteria did not all pass. See outputs/mvtec/voi_go_no_go.json."
        }
        exit 2
    }

    Invoke-Logged "ppo_pilot_pill" @(
        "scripts/tune_ppo.py", "--config", "configs/mvtec_hard.yaml",
        "--stage", "pilot", "--category", "pill", "--seed", "0",
        "--timesteps", "$TuneTimesteps", "--n-envs", "4", "--authorize-training"
    )

    $pilot = Get-Content -Raw -LiteralPath (Join-Path $OutputDir "ppo_best_params_pill.json") | ConvertFrom-Json
    if (-not $pilot.learning_gate) {
        Write-Status "ppo_pilot_pill" "blocked" @{
            reason = "No pilot configuration passed the sustained-learning gate."
        }
        exit 2
    }

    Invoke-Logged "ppo_shortlist_all" @(
        "scripts/tune_ppo.py", "--config", "configs/mvtec_hard.yaml",
        "--stage", "shortlist", "--pilot-category", "pill",
        "--shortlist-size", "2", "--category", "all", "--seed", "0",
        "--timesteps", "$TuneTimesteps", "--n-envs", "4", "--authorize-training"
    )

    Invoke-Logged "freeze_protocol" @(
        "scripts/freeze_protocol.py", "--config", "configs/mvtec_hard.yaml"
    )
    $protocol = Get-Content -Raw -LiteralPath (Join-Path $OutputDir "pretraining_protocol_v1.json") | ConvertFrom-Json
    foreach ($category in $protocol.eligible_categories) {
        foreach ($seed in 0, 1, 2) {
            $name = "pareto_${category}_s${seed}"
            $marker = Join-Path $OutputDir "pareto_calibration_v1_${category}_s${seed}.json"
            if (-not $Force -and (Test-Path -LiteralPath $marker)) { continue }
            Invoke-Logged $name @(
                "-m", "activevision.experiments.pareto_sweep",
                "--config", "configs/mvtec_hard.yaml", "--category", "$category",
                "--seed", "$seed", "--timesteps", "$ParetoTimesteps",
                "--cost-weights", "0.05", "0.2",
                "--pricings", "resident", "counterfactual", "--n-envs", "4",
                "--authorize-training"
            )
        }
    }
    Write-Status "protocol" "complete" @{
        eligible_categories = @($protocol.eligible_categories)
        excluded_categories = @($protocol.excluded_categories)
    }
} catch {
    Write-Status "protocol" "failed" @{ error = $_.Exception.Message }
    throw
}
