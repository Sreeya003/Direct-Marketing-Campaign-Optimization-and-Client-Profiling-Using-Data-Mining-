### ASDS6303 Group-3 Final Project
##  Direct Marketing Campaign Optimization & Client Profiling
# Venkata Satya Sreeya Chandrapati
# Krina Narendra Moradiya
# Harshith Sai Kona

# using bank-full.csv dataset

# 1. Packages and Reproducibility

required_packages <- c(
  "MASS", "dplyr", "tidyr", "ggplot2", "caret",
  "e1071", "class", "C50", "corrplot", "cluster",
  "knitr", "PRROC", "scales", "tibble", "arules"
)

missing_packages <- required_packages[
  !vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)
]

if (length(missing_packages) > 0) {
  stop(
    paste(
      "Install the following packages before running:",
      paste(missing_packages, collapse = ", ")
    )
  )
}

invisible(lapply(setdiff(required_packages, "arules"), library, character.only = TRUE))

#set seed for the project using one of our uta IDs
seed_value <- 251
set.seed(seed_value)

# Set TRUE to display additional technical diagnostics.
show_diagnostics <- FALSE

report_table <- function(data, caption, digits = 2) {
  cat("\\n", caption, "\\n", sep = "")
  print(as.data.frame(data), digits = digits, row.names = FALSE)
  invisible(data)
}

report_diagnostic <- function(...) {
  cat(paste(capture.output(...), collapse = "\\n"), "\\n")
}

pct <- function(x) scales::percent(x, accuracy = 0.1)
pct100 <- function(x) scales::number(x, accuracy = 0.1, suffix = "%")
strategy_colors <- c("Original" = "#285B80", "Oversampled" = "#159A9C")
algorithm_colors <- c("C5.0" = "#285B80", "Naive Bayes" = "#D18B37",
                      "KNN" = "#159A9C", "LDA" = "#8A6AA3")
report_theme <- function(base_size = 12) {
  theme_minimal(base_size = base_size) +
    theme(plot.title = element_text(face = "bold", color = "#173F5B"),
          plot.subtitle = element_text(color = "#526575", size = rel(0.88),
                                       margin = margin(b = 10)),
          panel.grid.minor = element_blank(),
          panel.grid.major.x = element_blank(),
          legend.position = "bottom",
          strip.text = element_text(face = "bold", color = "#173F5B"),
          plot.caption = element_text(hjust = 0, color = "#526575", size = rel(0.8)),
          plot.margin = margin(12, 18, 12, 12))
}


# 2. Load and Understand the Raw Data

data_path <- "bank-full.csv"
if (!file.exists(data_path)) {
  stop("Place bank-full.csv in the current working directory before running.")
}

bank_data <- read.csv(
  data_path,
  sep = ";",
  stringsAsFactors = TRUE
)

report_table(data.frame(
  Measure = c("Customer records", "Predictors", "Target", "Subscribed", "Not subscribed"),
  Value = c(scales::comma(nrow(bank_data)), ncol(bank_data) - 1L,
            "Term deposit (yes / no)", pct(mean(bank_data$y == "yes")),
            pct(mean(bank_data$y == "no")))
), "Dataset at a glance")
if (show_diagnostics) {
  report_diagnostic(str(bank_data))
  report_diagnostic(print(summary(bank_data)))
}


# 2.1 Initial Data-Quality Check

duplicate_count <- sum(duplicated(bank_data))
report_table(data.frame(
  Quality_Check = c("Explicit missing values", "Exact duplicate rows"),
  Count = c(sum(is.na(bank_data)), duplicate_count)
), "Raw data quality")

unknown_counts_raw <- sapply(
  bank_data,
  function(x) {
    if (is.factor(x) || is.character(x)) {
      sum(as.character(x) == "unknown", na.rm = TRUE)
    } else {
      0
    }
  }
)

unknown_summary_raw <- data.frame(
  Variable = names(unknown_counts_raw),
  Unknown_Count = as.integer(unknown_counts_raw)
) %>%
  dplyr::filter(Unknown_Count > 0) %>%
  dplyr::mutate(
    Unknown_Percent = round(100 * Unknown_Count / nrow(bank_data), 2)
  ) %>%
  dplyr::arrange(dplyr::desc(Unknown_Count))

report_table(
  unknown_summary_raw,
  caption = "Recorded Unknown Categories in the Raw Dataset"
)

variable_summary <- data.frame(
  Variable = names(bank_data),
  Type = sapply(bank_data, function(x) class(x)[1]),
  Unique_Values = sapply(bank_data, dplyr::n_distinct)
)

report_table(
  variable_summary,
  caption = "Raw Variable Types and Cardinality"
)


# 3.1 Term Deposit Subscription Distribution

class_distribution <- bank_data %>%
  dplyr::count(y) %>%
  dplyr::mutate(
    proportion = n / sum(n),
    percentage = 100 * proportion
  )

p_class <- ggplot(
  class_distribution,
  aes(x = y, y = n, fill = y)
) +
  geom_col(width = 0.65) +
  scale_fill_manual(values = c("no" = "red", "yes" = "darkgreen")) +
  geom_text(
    aes(label = paste0(round(percentage, 1), "%")),
    vjust = -0.4,
    size = 4,
    fontface = "bold"
  ) +
  labs(
    title = "Term Deposit Subscription Distribution",
    x = "Subscription Outcome",
    y = "Number of Clients"
  ) +
  theme_minimal() +
  theme(
    legend.position = "none",
    plot.title = element_text(face = "bold")
  )

print(p_class)


# 3.2 Age Distribution by Subscription Outcome

p_age <- ggplot(
  bank_data,
  aes(x = y, y = age, fill = y)
) +
  geom_boxplot(outlier.alpha = 0.15) +
  scale_fill_manual(values = c("no" = "red", "yes" = "darkgreen")) +
  labs(
    title = "Age Distribution by Subscription Outcome",
    x = "Subscription Outcome",
    y = "Age"
  ) +
  theme_minimal() +
  theme(
    legend.position = "none",
    plot.title = element_text(face = "bold")
  )

print(p_age)


# 3.3 Account Balance by Subscription Outcome

p_balance <- ggplot(
  bank_data,
  aes(x = y, y = balance, fill = y)
) +
  geom_boxplot(outlier.alpha = 0.10) +
  scale_fill_manual(values = c("no" = "red", "yes" = "darkgreen")) +
  coord_cartesian(
    ylim = quantile(bank_data$balance, probs = c(0.01, 0.99), na.rm = TRUE)
  ) +
  labs(
    title = "Account Balance by Subscription Outcome",
    subtitle = "Central 98% displayed; raw observations are not removed",
    x = "Subscription Outcome",
    y = "Account Balance"
  ) +
  theme_minimal() +
  theme(
    legend.position = "none",
    plot.title = element_text(face = "bold")
  )

print(p_balance)


# 3.4 Subscription Rate by Job Category

job_subscription <- bank_data %>%
  dplyr::group_by(job) %>%
  dplyr::summarise(
    Clients = dplyr::n(),
    Subscriptions = sum(y == "yes"),
    Subscription_Rate = mean(y == "yes"),
    .groups = "drop"
  ) %>%
  dplyr::arrange(dplyr::desc(Subscription_Rate))

p_job <- ggplot(
  job_subscription,
  aes(
    x = reorder(job, Subscription_Rate),
    y = Subscription_Rate,
    fill = Subscription_Rate
  )
) +
  geom_col() +
  geom_text(
    aes(
      label = paste0(
        scales::percent(Subscription_Rate, accuracy = 0.1),
        "\n(n=", Clients, ")"
      )
    ),
    hjust = -0.05,
    size = 3
  ) +
  scale_fill_gradient(low = "skyblue", high = "darkblue") +
  scale_y_continuous(
    labels = scales::percent_format(),
    expand = expansion(mult = c(0, 0.22))
  ) +
  coord_flip(clip = "off") +
  labs(
    title = "Subscription Rate by Job Category",
    x = "Job",
    y = "Subscription Rate",
    fill = "Rate"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(face = "bold"))

print(p_job)


# 3.5 Subscription Rate by Contact Month

month_order <- c(
  
  "jan", "feb", "mar", "apr", "may", "jun",
  "jul", "aug", "sep", "oct", "nov", "dec"
)

overall_rate <- mean(bank_data$y == "yes", na.rm = TRUE)

month_subscription <- bank_data %>%
  mutate(month_plot = factor(as.character(month), levels = month_order)) %>%
  group_by(month_plot) %>%
  summarise(
    clients = n(),
    subscriptions = sum(y == "yes"),
    subscription_rate = mean(y == "yes"),
    .groups = "drop"
  ) %>%
  arrange(month_plot) %>%
  mutate(
    # Capitalize month and add sample size below it
    month_label = paste0(
      tools::toTitleCase(as.character(month_plot)),
      "\n(n=", scales::comma(clients), ")"
    ),
    month_label = factor(month_label, levels = month_label),
    is_peak = subscription_rate > 0.30
  )

p_month <- ggplot(
  month_subscription,
  aes(x = month_label, y = subscription_rate, group = 1)
) +
  # Soft shaded area under the line
  geom_area(fill = "#005F73", alpha = 0.08) +
  # Overall average reference line
  geom_hline(
    yintercept = overall_rate,
    linetype = "dashed",
    color = "grey45",
    linewidth = 0.6
  ) +
  annotate(
    "text",
    x = 12.4,
    y = overall_rate,
    label = paste0("Overall Avg: ", scales::percent(overall_rate, accuracy = 0.1)),
    hjust = 1,
    vjust = -0.6,
    size = 3.2,
    color = "grey35",
    fontface = "italic"
  ) +
  # Main line and highlighted points
  geom_line(color = "#005F73", linewidth = 1) +
  geom_point(aes(color = is_peak), size = 3.2, show.legend = FALSE) +
  # White-backed labels so they never clash with the line
  geom_label(
    aes(
      label = scales::percent(subscription_rate, accuracy = 0.1),
      color = is_peak
    ),
    vjust = -0.55,
    size = 3.1,
    fontface = "bold",
    fill = scales::alpha("white", 0.85),
    label.size = 0,
    label.padding = unit(0.12, "lines"),
    show.legend = FALSE
  ) +
  scale_color_manual(values = c("FALSE" = "#005F73", "TRUE" = "#C1121F")) +
  scale_y_continuous(
    labels = scales::percent_format(accuracy = 1),
    limits = c(0, max(month_subscription$subscription_rate) * 1.15),
    expand = c(0, 0)
  ) +
  labs(
    title = "Subscription Rate by Contact Month",
    subtitle = "Peak conversion months (>30%, highlighted in red) often coincide with lower contact volume",
    x = NULL,
    y = "Subscription Rate"
  ) +
  theme_minimal(base_size = 11) +
  theme(
    plot.title = element_text(face = "bold", size = 14, color = "#1A1A1A"),
    plot.subtitle = element_text(size = 10, color = "grey40", margin = margin(b = 12)),
    panel.grid.major.x = element_blank(),
    panel.grid.minor = element_blank(),
    axis.text.x = element_text(size = 8.5, color = "grey20"),
    axis.text.y = element_text(color = "grey30"),
    axis.title.y = element_text(margin = margin(r = 10), face = "bold", color = "grey25")
  )

print(p_month)


# 3.6 Previous Campaign Outcome vs Current Subscription

outcome_heatmap <- bank_data %>%
  dplyr::count(poutcome, y) %>%
  dplyr::group_by(poutcome) %>%
  dplyr::mutate(percentage = n / sum(n) * 100) %>%
  dplyr::ungroup()

p_outcome_heatmap <- ggplot(
  outcome_heatmap,
  aes(x = y, y = poutcome, fill = percentage)
) +
  geom_tile(color = "white", linewidth = 1) +
  geom_text(
    aes(label = paste0(n, "\n", round(percentage, 1), "%")),
    color = "white",
    size = 4,
    fontface = "bold"
  ) +
  scale_fill_gradient(low = "lightblue", high = "darkblue") +
  labs(
    title = "Previous Campaign Outcome vs Current Subscription",
    subtitle = "Counts and current-outcome percentages within each raw previous outcome",
    x = "Current Subscription Outcome",
    y = "Previous Campaign Outcome",
    fill = "Percentage"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(face = "bold"),
    panel.grid = element_blank()
  )

print(p_outcome_heatmap)


# 3.7 Campaign Contacts vs Subscription Rate

campaign_subscription <- bank_data %>%
  dplyr::mutate(
    campaign_group = dplyr::case_when(
      campaign == 1 ~ "1",
      campaign == 2 ~ "2",
      campaign == 3 ~ "3",
      campaign == 4 ~ "4",
      campaign == 5 ~ "5",
      campaign >= 6 & campaign <= 10 ~ "6-10",
      campaign > 10 ~ "11+"
    ),
    campaign_group = factor(
      campaign_group,
      levels = c("1", "2", "3", "4", "5", "6-10", "11+")
    )
  ) %>%
  dplyr::group_by(campaign_group) %>%
  dplyr::summarise(
    Clients = dplyr::n(),
    Subscriptions = sum(y == "yes"),
    Subscription_Rate = mean(y == "yes"),
    .groups = "drop"
  )

p_campaign <- ggplot(
  campaign_subscription,
  aes(x = campaign_group, y = Subscription_Rate, fill = Subscription_Rate)
) +
  geom_col(width = 0.7) +
  geom_text(
    aes(
      label = paste0(
        scales::percent(Subscription_Rate, accuracy = 0.1),
        "\n(n=", Clients, ")"
      )
    ),
    vjust = -0.35,
    size = 3
  ) +
  scale_fill_gradient(low = "lightblue", high = "darkblue") +
  scale_y_continuous(
    labels = scales::percent_format(),
    expand = expansion(mult = c(0, 0.18))
  ) +
  labs(
    title = "Campaign Contacts vs Subscription Rate",
    subtitle = "Current-campaign contact frequency grouped for readability",
    x = "Number of Campaign Contacts",
    y = "Subscription Rate",
    fill = "Rate"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(face = "bold"))

print(p_campaign)


# 3.8 Numerical Correlation in the Raw Data

numeric_eda <- bank_data %>%
  dplyr::select(
    age,
    balance,
    day,
    duration,
    campaign,
    pdays,
    previous
  )

cor_matrix <- cor(numeric_eda, use = "complete.obs")

corrplot::corrplot(
  cor_matrix,
  method = "color",
  type = "upper",
  col = colorRampPalette(c("darkblue", "white", "darkred"))(200),
  addCoef.col = "black",
  number.cex = 0.75,
  tl.col = "black",
  tl.srt = 45,
  diag = FALSE
)


# 4.1 Create the Clean Analysis Copy

# Exact duplicates are not automatically deleted because the public data do not
# contain a unique customer identifier. In this dataset the duplicate count is zero.
bank_clean <- bank_data

# Convert target variable to factor
bank_clean$y <- factor(
  bank_clean$y,
  levels = c("no", "yes")
)

# Convert categorical variables to factors
categorical_vars <- c(
  "job", "marital", "education", "default",
  "housing", "loan", "contact"
)

bank_clean[categorical_vars] <- lapply(
  bank_clean[categorical_vars],
  factor
)

# Arrange months in chronological order
month_order <- c(
  "jan", "feb", "mar", "apr",
  "may", "jun", "jul", "aug",
  "sep", "oct", "nov", "dec"
)

bank_clean$month <- factor(
  bank_clean$month,
  levels = month_order
)

# Verify the cleaned dataset without printing long raw console summaries.
report_table(data.frame(
  Measure = c("Rows retained", "Columns", "Explicit missing values"),
  Value = c(nrow(bank_clean), ncol(bank_clean), sum(is.na(bank_clean)))
), "Clean analysis copy")
if (show_diagnostics) {
  report_diagnostic(str(bank_clean))
  report_diagnostic(print(head(bank_clean)))
  report_diagnostic(print(colSums(is.na(bank_clean))))
}


# 4.2 Investigate the Meaning of `poutcome = unknown`

previous_history_check <- bank_clean %>%
  dplyr::mutate(
    Previous_Contact_Status = dplyr::case_when(
      previous == 0 & pdays == -1 ~ "Not previously contacted",
      TRUE ~ "Previously contacted"
    )
  ) %>%
  dplyr::count(
    poutcome,
    Previous_Contact_Status,
    name = "Customers"
  ) %>%
  dplyr::group_by(poutcome) %>%
  dplyr::mutate(
    Percent_Within_Poutcome = round(
      100 * Customers / sum(Customers), 2
    )
  ) %>%
  dplyr::ungroup()

# Display the first table
print(
  knitr::kable(
    previous_history_check,
    digits = 2,
    caption = "Previous Outcome Checked Against Previous Contact History"
  )
)

# Investigate unknown previous outcomes separately
poutcome_unknown_check <- bank_clean %>%
  dplyr::filter(poutcome == "unknown") %>%
  dplyr::summarise(
    Unknown_Poutcome_Customers = dplyr::n(),

    Never_Previously_Contacted =
      sum(previous == 0 & pdays == -1),

    Previously_Contacted_But_Outcome_Unknown =
      sum(!(previous == 0 & pdays == -1)),

    Percent_Never_Contacted = round(
      100 * Never_Previously_Contacted /
        Unknown_Poutcome_Customers, 2
    ),

    Percent_Contacted_Unknown = round(
      100 * Previously_Contacted_But_Outcome_Unknown /
        Unknown_Poutcome_Customers, 2
    )
  )

# Display the second table
print(
  knitr::kable(
    poutcome_unknown_check,
    digits = 2,
    caption = "Meaning of the Raw Unknown Previous Outcome"
  )
)


# 4.3 Engineer Previous-Campaign History

bank_clean <- bank_clean %>%
  dplyr::mutate(
    previously_contacted = factor(
      ifelse(previous > 0, "yes", "no"),
      levels = c("no", "yes")
    ),

    previous_campaign_status = dplyr::case_when(
      previous == 0 & pdays == -1 ~ "no_previous_campaign",
      poutcome == "success" ~ "success",
      poutcome == "failure" ~ "failure",
      poutcome == "other" ~ "other",
      TRUE ~ "unknown_previous_outcome"
    ),

    previous_campaign_status = factor(
      previous_campaign_status,
      levels = c(
        "no_previous_campaign",
        "failure",
        "other",
        "success",
        "unknown_previous_outcome"
      )
    ),

    # 0 is a modeling placeholder for customers with no earlier campaign.
    # previous_campaign_status retains the reason that the original pdays was -1.
    pdays_clean = ifelse(previous > 0, pdays, 0)
  )

previous_status_summary <- bank_clean %>%
  dplyr::count(previous_campaign_status, name = "Customers") %>%
  dplyr::mutate(Percentage = 100 * Customers / sum(Customers))

report_table(
  previous_status_summary,
  digits = 2,
  caption = "Previous Campaign Status After Feature Engineering"
)


# 4.4 Final Variable Decisions

variable_decisions <- data.frame(
  Variable = c(
    "job / education / contact",
    "poutcome",
    "pdays",
    "previous",
    "duration",
    "month"
  ),
  Decision = c(
    "Keep recorded unknown as a factor level",
    "Replace in prediction with previous_campaign_status",
    "Replace in prediction with pdays_clean",
    "Keep as prior-contact frequency",
    "Keep for descriptive PCA only; exclude from predictive models",
    "Keep as a nominal factor with calendar-ordered levels"
  )
)

report_table(variable_decisions, caption = "Final Cleaning and Modeling Decisions")


# 5. Principal Component Analysis

pca_data <- bank_clean %>%
  dplyr::select(
    age,
    balance,
    day,
    duration,
    campaign,
    pdays_clean,
    previous
  )

pca_model <- prcomp(
  pca_data,
  center = TRUE,
  scale. = TRUE
)

pca_variance_share <- pca_model$sdev^2 / sum(pca_model$sdev^2)
pca_cumulative <- cumsum(pca_variance_share)

pca_variance <- data.frame(
  PC = factor(
    paste0("PC", seq_along(pca_variance_share)),
    levels = paste0("PC", seq_along(pca_variance_share))
  ),
  Variance = 100 * pca_variance_share,
  Cumulative = 100 * pca_cumulative
)

report_table(
  pca_variance,
  digits = 2,
  caption = "PCA Explained and Cumulative Variance"
)

pcs_90 <- which(pca_cumulative >= 0.90)[1]
cat("Components required to retain at least 90% variance:", pcs_90, "\n")

p_pca_scree <- ggplot(pca_variance, aes(PC, Variance, group = 1)) +
  geom_col(fill = "#4361EE", width = 0.65) +
  geom_line(aes(y = Cumulative), color = "#D00000", linewidth = 1) +
  geom_point(aes(y = Cumulative), color = "#D00000", size = 2.5) +
  geom_hline(yintercept = 90, linetype = "dashed") +
  labs(
    title = "PCA Variance Explained",
    subtitle = "Bars = individual variance; red line = cumulative variance",
    x = "Principal Component",
    y = "Variance Explained (%)"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(face = "bold"))

print(p_pca_scree)

loading_count <- min(4, ncol(pca_model$rotation))
loading_data <- as.data.frame(
  pca_model$rotation[, seq_len(loading_count), drop = FALSE]
) %>%
  tibble::rownames_to_column("Variable") %>%
  tidyr::pivot_longer(
    cols = starts_with("PC"),
    names_to = "Component",
    values_to = "Loading"
  )

p_loading <- ggplot(
  loading_data,
  aes(Component, Variable, fill = Loading)
) +
  geom_tile(color = "white") +
  geom_text(aes(label = round(Loading, 2)), size = 3) +
  scale_fill_gradient2(
    low = "#3A0CA3",
    mid = "white",
    high = "#F72585",
    midpoint = 0
  ) +
  labs(
    title = "PCA Loading Heatmap",
    x = "Principal Component",
    y = NULL,
    fill = "Loading"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(face = "bold"))

print(p_loading)

pca_scores <- as.data.frame(pca_model$x[, 1:2, drop = FALSE])
pca_scores$y <- bank_clean$y

pc1_limits <- quantile(pca_scores$PC1, c(0.01, 0.99), na.rm = TRUE)
pc2_limits <- quantile(pca_scores$PC2, c(0.01, 0.99), na.rm = TRUE)

p_pca_projection <- ggplot(
  pca_scores,
  aes(PC1, PC2, color = y)
) +
  geom_point(alpha = 0.25, size = 0.6) +
  scale_color_manual(
    values = c("no" = "darkgrey", "yes" = "darkblue"),
    labels = c("no" = "No", "yes" = "Yes")
  ) +
  guides(
    color = guide_legend(
      override.aes = list(alpha = 1, size = 3.5)
    )
  ) +
  coord_cartesian(xlim = pc1_limits, ylim = pc2_limits) +
  labs(
    title = "Customers on the First Two Principal Components",
    subtitle = "Central 98% displayed; PCA is exploratory, not the final classifier",
    color = "Subscribed"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(face = "bold"),
    legend.position = "top",
    legend.title = element_text(face = "bold", size = 10),
    legend.text = element_text(size = 10)
  )

print(p_pca_projection)


# 6.1 Prepare and Standardize Clustering Variables

cluster_data <- bank_clean %>%
  dplyr::select(age, balance, campaign, previous)

# K-Means is distance based, so all four variables are standardized.
cluster_scaled <- scale(cluster_data)

if (show_diagnostics) report_diagnostic(print(summary(cluster_data)))


# 6.2 Select the Number of Clusters

set.seed(seed_value)

wss <- sapply(1:8, function(k) {
  kmeans(
    cluster_scaled,
    centers = k,
    nstart = 25,
    iter.max = 100
  )$tot.withinss
})

elbow_result <- data.frame(K = 1:8, WSS = wss)

p_elbow <- ggplot(elbow_result, aes(K, WSS)) +
  geom_line(linewidth = 1) +
  geom_point(size = 3) +
  scale_x_continuous(breaks = 1:8) +
  labs(
    title = "K-Means Elbow Plot",
    x = "Number of Clusters (K)",
    y = "Within-Cluster Sum of Squares"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(face = "bold"))

print(p_elbow)

# Use a reproducible sample for silhouette calculations to avoid creating
# a 45,211 x 45,211 distance matrix.
set.seed(seed_value)
sil_n <- min(5000, nrow(cluster_scaled))
sil_index <- sample(seq_len(nrow(cluster_scaled)), size = sil_n)
sil_data <- cluster_scaled[sil_index, , drop = FALSE]

silhouette_results <- data.frame(
  K = 2:8,
  Silhouette = NA_real_
)

for (k in 2:8) {
  set.seed(seed_value + k)
  km_temp <- kmeans(
    sil_data,
    centers = k,
    nstart = 25,
    iter.max = 100
  )

  sil_temp <- cluster::silhouette(
    km_temp$cluster,
    dist(sil_data)
  )

  silhouette_results$Silhouette[
    silhouette_results$K == k
  ] <- mean(sil_temp[, 3])
}

best_cluster_k <- silhouette_results$K[
  which.max(silhouette_results$Silhouette)
]

report_table(
  silhouette_results,
  digits = 3,
  caption = "Average Silhouette Width by Number of Clusters"
)

cat("Selected number of clusters from maximum silhouette:", best_cluster_k, "\n")

p_sil <- ggplot(
  silhouette_results,
  aes(K, Silhouette)
) +
  geom_line(linewidth = 1) +
  geom_point(size = 3) +
  geom_text(aes(label = round(Silhouette, 3)), vjust = -0.7, size = 3) +
  scale_x_continuous(breaks = 2:8) +
  labs(
    title = "K-Means Silhouette Analysis",
    subtitle = paste("Selected K =", best_cluster_k),
    x = "Number of Clusters (K)",
    y = "Average Silhouette Width"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(face = "bold"))

print(p_sil)


# 6.3 Fit and Profile the Final K-Means Solution

set.seed(seed_value)

kmeans_final <- kmeans(
  cluster_scaled,
  centers = best_cluster_k,
  nstart = 50,
  iter.max = 100
)

bank_cluster <- bank_clean %>%
  dplyr::mutate(Cluster = factor(kmeans_final$cluster))

cluster_profile <- bank_cluster %>%
  dplyr::group_by(Cluster) %>%
  dplyr::summarise(
    Customers = dplyr::n(),
    Avg_Age = round(mean(age), 1),
    Median_Age = round(median(age), 1),
    Avg_Balance = round(mean(balance), 1),
    Median_Balance = round(median(balance), 1),
    Avg_Campaign = round(mean(campaign), 2),
    Median_Campaign = round(median(campaign), 1),
    Avg_Previous = round(mean(previous), 2),
    Median_Previous = round(median(previous), 1),
    Subscription_Rate = round(100 * mean(y == "yes"), 1),
    .groups = "drop"
  )

report_table(
  cluster_profile,
  caption = "K-Means Customer Segment Profiles"
)

cluster_centers <- as.data.frame(kmeans_final$centers)
cluster_centers$Cluster <- factor(seq_len(nrow(cluster_centers)))
cluster_centers <- cluster_centers %>%
  dplyr::select(Cluster, dplyr::everything()) %>%
  dplyr::mutate(dplyr::across(where(is.numeric), ~ round(.x, 2)))

report_table(
  cluster_centers,
  caption = "Standardized K-Means Cluster Centers"
)

p_cluster_subscription <- ggplot(
  cluster_profile,
  aes(
    x = reorder(Cluster, Subscription_Rate),
    y = Subscription_Rate,
    fill = Cluster
  )
) +
  geom_col(width = 0.7, show.legend = FALSE) +
  geom_text(
    aes(label = paste0(Subscription_Rate, "%")),
    hjust = -0.2,
    fontface = "bold"
  ) +
  coord_flip() +
  scale_y_continuous(expand = expansion(mult = c(0, 0.15))) +
  labs(
    title = "Observed Subscription Rate by K-Means Segment",
    subtitle = "Subscription outcome was not used to form the clusters",
    x = "Customer Segment",
    y = "Subscription Rate (%)"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(face = "bold"))

print(p_cluster_subscription)

tryCatch({
  feature_labels <- c(age = "age", balance = "account balance",
                      campaign = "campaign contacts", previous = "previous contacts")
  total_customers <- sum(cluster_profile$Customers)
  cat("\n**Segment descriptions** (\"above\" or \"below\" means more than 0.5 standard deviations from the overall average):\n\n")
  for (i in seq_len(nrow(cluster_profile))) {
    z <- unlist(cluster_centers[i, names(feature_labels)])
    high <- feature_labels[names(z)[z >= 0.5]]
    low <- feature_labels[names(z)[z <= -0.5]]
    cat(paste0(
      "- **Cluster ", cluster_profile$Cluster[i], "**: ",
      scales::comma(cluster_profile$Customers[i]), " customers (",
      pct(cluster_profile$Customers[i] / total_customers), "); ",
      "above average: ", if (length(high) > 0) paste(high, collapse = ", ") else "none", "; ",
      "below average: ", if (length(low) > 0) paste(low, collapse = ", ") else "none", "; ",
      "observed subscription rate ", pct100(cluster_profile$Subscription_Rate[i]), ".\n"
    ))
  }
  cat("\n")
}, error = function(e) cat("\n*(Automatic segment descriptions unavailable.)*\n\n"))


# 6.4 Sensitivity Check for Skewed K-Means Inputs

cluster_transformed <- bank_clean %>%
  dplyr::transmute(
    age = age,
    balance_transformed = sign(balance) * log1p(abs(balance)),
    campaign_log = log1p(campaign),
    previous_log = log1p(previous)
  )

cluster_transformed_scaled <- scale(cluster_transformed)

# Compare both versions on the same silhouette sample and same K.
raw_sample <- cluster_scaled[sil_index, , drop = FALSE]
transformed_sample <- cluster_transformed_scaled[sil_index, , drop = FALSE]

set.seed(seed_value)
raw_check_fit <- kmeans(
  raw_sample,
  centers = best_cluster_k,
  nstart = 25,
  iter.max = 100
)

set.seed(seed_value)
transformed_check_fit <- kmeans(
  transformed_sample,
  centers = best_cluster_k,
  nstart = 25,
  iter.max = 100
)

raw_check_sil <- mean(
  cluster::silhouette(raw_check_fit$cluster, dist(raw_sample))[, 3]
)

transformed_check_sil <- mean(
  cluster::silhouette(
    transformed_check_fit$cluster,
    dist(transformed_sample)
  )[, 3]
)

report_table(
  data.frame(
    Version = c(
      "Standardized raw variables",
      "Signed/log transformed + standardized"
    ),
    Average_Silhouette = c(
      raw_check_sil,
      transformed_check_sil
    )
  ),
  digits = 3,
  caption = "K-Means Sensitivity to Skewed-Variable Transformation"
)


# 7.1 Build the Prediction Dataset and Split the Data

# Create the prediction dataset
model_data <- bank_clean %>%
  dplyr::select(
    age,
    job,
    marital,
    education,
    default,
    balance,
    housing,
    loan,
    contact,
    day,
    month,
    campaign,
    previous,
    pdays_clean,
    previous_campaign_status,
    y
  )

# Define the target variable
model_data$y <- factor(
  model_data$y,
  levels = c("no", "yes")
)


# Step 1: Separate 85% development and 15% testing data


set.seed(seed_value)

development_index <- caret::createDataPartition(
  model_data$y,
  p = 0.85,
  list = FALSE
)

development_data <- model_data[
  development_index, , drop = FALSE
]

test_data <- model_data[
  -development_index, , drop = FALSE
]


# Step 2: Divide development data into training and validation


set.seed(seed_value + 1L)

fit_index <- caret::createDataPartition(
  development_data$y,
  p = 70 / 85,
  list = FALSE
)

train_data <- development_data[
  fit_index, , drop = FALSE
]

validation_data <- development_data[
  -fit_index, , drop = FALSE
]


# Step 3: Verify that all observations are accounted for


stopifnot(
  nrow(train_data) +
  nrow(validation_data) +
  nrow(test_data) == nrow(model_data)
)


# Step 4: Display dataset partition sizes


partition_summary <- data.frame(
  Dataset = c(
    "Training",
    "Validation",
    "Testing"
  ),
  Observations = c(
    nrow(train_data),
    nrow(validation_data),
    nrow(test_data)
  )
) %>%
  dplyr::mutate(
    Percentage = 100 * Observations / nrow(model_data)
  )

print(
  knitr::kable(
    partition_summary,
    digits = 2,
    caption = "Training, Validation and Testing Dataset Sizes"
  )
)


# Step 5: Verify class distributions within each partition


split_summary <- dplyr::bind_rows(
  
  train_data %>%
    dplyr::count(y) %>%
    dplyr::mutate(Dataset = "Training - Original"),
  
  validation_data %>%
    dplyr::count(y) %>%
    dplyr::mutate(Dataset = "Validation - Original"),
  
  test_data %>%
    dplyr::count(y) %>%
    dplyr::mutate(Dataset = "Test - Untouched")
  
) %>%
  dplyr::group_by(Dataset) %>%
  dplyr::mutate(
    Percentage = 100 * n / sum(n)
  ) %>%
  dplyr::ungroup()

print(
  knitr::kable(
    split_summary,
    digits = 2,
    caption = "Stratified Training / Validation / Test Split (70/15/15)"
  )
)


# 7.2 Association Rule Mining (Apriori)

# Convert continuous/count features to meaningful categories.
# All columns are factors so each row becomes a set of categorical items.
prepare_rule_data <- function(data) {
  data %>%
    dplyr::transmute(
    age_group = cut(age, breaks = c(-Inf, 29, 44, 59, Inf),
                    labels = c("Under 30", "30-44", "45-59", "60+")),
    balance_group = cut(balance, breaks = c(-Inf, 0, 500, 2000, Inf),
                        labels = c("Nonpositive", "1-500", "501-2000", "2001+")),
    campaign_group = cut(campaign, breaks = c(-Inf, 1, 3, 5, Inf),
                         labels = c("1", "2-3", "4-5", "6+")),
    job = factor(job),
    marital = factor(marital),
    education = factor(education),
    housing = factor(housing),
    loan = factor(loan),
    contact = factor(contact),
    month = factor(month),
    previous_campaign_status = factor(previous_campaign_status),
    y = factor(y, levels = c("no", "yes"))
    )
}

rule_data <- prepare_rule_data(train_data)
rule_transactions <- methods::as(as.data.frame(rule_data), "transactions")
stopifnot("y=yes" %in% arules::itemLabels(rule_transactions))

# Settings are specified before inspecting the rules.
# Support >= 0.5% of all training records; confidence >= 20%;
# 1-3 antecedent items plus the single consequent y=yes.
min_rule_support <- 0.005
min_rule_confidence <- 0.20

subscription_rules <- arules::apriori(
  rule_transactions,
  parameter = list(
    support = min_rule_support, confidence = min_rule_confidence,
    minlen = 2, maxlen = 4, target = "rules"
  ),
  appearance = list(rhs = "y=yes", none = "y=no", default = "lhs"),
  control = list(verbose = FALSE)
)

rules_before_filter <- length(subscription_rules)

if (length(subscription_rules) > 0L) {
  subscription_rules <- subscription_rules[!arules::is.redundant(subscription_rules)]
}
report_table(data.frame(
  Measure = c("Original training transactions", "Training subscription rate",
              "Rules generated", "Redundant rules removed", "Rules retained"),
  Value = c(scales::comma(length(rule_transactions)), pct(mean(train_data$y == "yes")),
            rules_before_filter, rules_before_filter - length(subscription_rules),
            length(subscription_rules))
), "Apriori results at a glance")

if (length(subscription_rules) > 0L) {
  rule_quality <- as.data.frame(arules::quality(subscription_rules))

  # Use arules' S4 label method explicitly: base labels() can return
  # item-matrix dimension labels instead of one label per rule.
  lhs_labels <- arules::labels(arules::lhs(subscription_rules))
  rhs_labels <- arules::labels(arules::rhs(subscription_rules))

  stopifnot(
    length(lhs_labels) == length(subscription_rules),
    length(rhs_labels) == length(subscription_rules),
    nrow(rule_quality) == length(subscription_rules)
  )

  rule_table <- data.frame(
    Antecedent = lhs_labels,
    Consequent = rhs_labels,
    Support = rule_quality$support,
    Confidence = rule_quality$confidence,
    Lift = rule_quality$lift,
    stringsAsFactors = FALSE
  ) %>%
    dplyr::arrange(dplyr::desc(Lift), dplyr::desc(Support), Antecedent) %>%
    dplyr::mutate(Rule = sprintf("R%02d", dplyr::row_number()))

  top_rules <- dplyr::slice_head(rule_table, n = 15)
  report_table(top_rules %>%
    dplyr::transmute(Rule, `Customer conditions` = Antecedent,
                     `Support` = pct(Support), `Confidence` = pct(Confidence),
                     `Lift (x)` = sprintf("%.2f", Lift)),
    "Top 15 non-redundant rules (all consequents: subscription = yes)")

  # Visualize all retained rules, not only those at the top of the table.
  p_rule_scatter <- ggplot(rule_table, aes(Support, Confidence, color = Lift)) +
    geom_point(alpha = 0.65, size = 2.2) +
    geom_hline(yintercept = mean(train_data$y == "yes"), linetype = "dashed", color = "grey40") +
    scale_x_continuous(labels = scales::label_percent(accuracy = 0.1)) +
    scale_y_continuous(labels = scales::label_percent()) +
    scale_color_gradient(low = "#9ECAE1", high = "#08519C") +
    labs(title = "Apriori: Support, Confidence and Lift",
         subtitle = "Rules with y = yes as the consequent; dashed line = training prevalence",
         x = "Support", y = "Confidence", color = "Rule lift") +
    theme_minimal() + theme(plot.title = element_text(face = "bold"))
  print(p_rule_scatter)

  p_rule_lift <- ggplot(top_rules, aes(reorder(Rule, Lift), Lift)) +
    geom_col(fill = "#276A90", width = 0.7) +
    geom_text(aes(label = sprintf("%.2fx", Lift)), hjust = -0.15, size = 3) +
    geom_hline(yintercept = 1, linetype = "dashed", color = "grey35") +
    scale_y_continuous(expand = expansion(mult = c(0, 0.15))) +
    coord_flip() +
    labs(title = "Highest-Lift Subscription Association Rules",
         subtitle = "Rule identifiers correspond to the table above",
         x = "Rule identifier", y = "Association-rule lift") +
    theme_minimal() + theme(plot.title = element_text(face = "bold"))
  print(p_rule_lift)
} else {
  rule_table <- data.frame()
  cat("No rules met the prespecified criteria; report this rather than inventing rules.\n")
}

tryCatch({
  if (nrow(rule_table) > 0L) {
    train_rate <- mean(train_data$y == "yes")
    n_show <- min(3L, nrow(rule_table))
    item_counts <- sort(table(unlist(strsplit(gsub("[{}]", "", top_rules$Antecedent), ","))),
                        decreasing = TRUE)
    common_items <- paste0("`", names(item_counts)[seq_len(min(3L, length(item_counts)))], "`",
                           collapse = ", ")
    cat("\n**What the rules show:**\n\n")
    cat("- **Lift floor.** The minimum confidence (", pct(min_rule_confidence),
        ") is above the training subscription rate (", pct(train_rate),
        "), so every retained rule has a lift of at least ",
        sprintf("%.2f", min_rule_confidence / train_rate),
        ". What distinguishes the rules is how far above that floor they sit and how much support they have.\n",
        sep = "")
    cat("- **Strongest rules by lift:**\n")
    for (i in seq_len(n_show)) {
      cat("    - `", rule_table$Antecedent[i], "`: confidence ", pct(rule_table$Confidence[i]),
          ", lift ", sprintf("%.2f", rule_table$Lift[i]), "x, support ",
          pct(rule_table$Support[i]), "\n", sep = "")
    }
    cat("- **Recurring conditions** in the top 15 rules: ", common_items, ".\n", sep = "")
    cat("\n")
  }
}, error = function(e) cat("\n*(Automatic rule summary unavailable.)*\n\n"))


# 7.3 Validate the Top Association Rules

validation_rule_data <- prepare_rule_data(validation_data)

# The existing antecedent labels contain comma-separated variable=value items.
# Match the fixed conditions directly so absent validation categories are safe.
evaluate_antecedent <- function(antecedent, data) {
  items <- strsplit(gsub("[{}]", "", antecedent), ",", fixed = TRUE)[[1]]
  items <- trimws(items)
  matched <- rep(TRUE, nrow(data))
  for (item in items) {
    parts <- strsplit(item, "=", fixed = TRUE)[[1]]
    stopifnot(length(parts) == 2L, parts[1] %in% names(data))
    current_match <- as.character(data[[parts[1]]]) == parts[2]
    matched <- matched & !is.na(current_match) & current_match
  }
  positives <- sum(matched & data$y == "yes")
  coverage <- sum(matched)
  confidence <- if (coverage > 0) positives / coverage else NA_real_
  data.frame(Matches = coverage, Subscribers = positives,
             Support = positives / nrow(data), Confidence = confidence,
             Lift = confidence / mean(data$y == "yes"))
}

rule_validation <- data.frame()
if (nrow(rule_table) > 0L) {
  fixed_rules <- dplyr::slice_head(rule_table, n = 5)
  rule_validation <- dplyr::bind_rows(lapply(seq_len(nrow(fixed_rules)), function(i) {
    tr <- evaluate_antecedent(fixed_rules$Antecedent[i], rule_data)
    va <- evaluate_antecedent(fixed_rules$Antecedent[i], validation_rule_data)
    # Check the direct rule calculation against the original Apriori output.
    stopifnot(abs(tr$Support - fixed_rules$Support[i]) < 1e-8,
              abs(tr$Confidence - fixed_rules$Confidence[i]) < 1e-8)
    data.frame(Rule = fixed_rules$Rule[i], Train_Confidence = tr$Confidence,
               Train_Lift = tr$Lift, Valid_Matches = va$Matches,
               Valid_Subscribers = va$Subscribers, Valid_Support = va$Support,
               Valid_Confidence = va$Confidence, Valid_Lift = va$Lift)
  }))
}
reference_condition <- "{previous_campaign_status=success}"
tr_ref <- evaluate_antecedent(reference_condition, rule_data)
va_ref <- evaluate_antecedent(reference_condition, validation_rule_data)
rule_validation <- dplyr::bind_rows(rule_validation, data.frame(
  Rule = "Previous success only", Train_Confidence = tr_ref$Confidence,
  Train_Lift = tr_ref$Lift, Valid_Matches = va_ref$Matches,
  Valid_Subscribers = va_ref$Subscribers, Valid_Support = va_ref$Support,
  Valid_Confidence = va_ref$Confidence, Valid_Lift = va_ref$Lift))

fmt_rule_pct <- function(x) ifelse(is.na(x), "n/a", pct(x))
report_table(rule_validation %>% dplyr::transmute(
  Rule, `Train conf.` = fmt_rule_pct(Train_Confidence),
  `Valid n` = Valid_Matches, `Valid yes` = Valid_Subscribers,
  `Valid conf.` = fmt_rule_pct(Valid_Confidence),
  `Valid support` = fmt_rule_pct(Valid_Support), `Train lift` = round(Train_Lift, 2), `Valid lift` = round(Valid_Lift, 2)),
  "Fixed training rules checked on validation customers")


# 8. Training-Only Treatment of Class Imbalance

set.seed(seed_value)

train_no <- train_data %>%
  dplyr::filter(y == "no")

train_yes <- train_data %>%
  dplyr::filter(y == "yes")

target_yes <- round(nrow(train_no) / 2)

train_balanced <- dplyr::bind_rows(
  train_no,
  train_yes %>%
    dplyr::slice_sample(n = target_yes, replace = TRUE)
) %>%
  dplyr::slice_sample(prop = 1)

balance_comparison <- dplyr::bind_rows(
  train_data %>%
    dplyr::count(y) %>%
    dplyr::mutate(Training_Data = "Original"),
  train_balanced %>%
    dplyr::count(y) %>%
    dplyr::mutate(Training_Data = "Oversampled")
) %>%
  dplyr::group_by(Training_Data) %>%
  dplyr::mutate(Percentage = 100 * n / sum(n)) %>%
  dplyr::ungroup()

report_table(
  balance_comparison,
  digits = 2,
  caption = "Training Distribution Before and After Random Oversampling"
)


# 9. Evaluation Functions

get_metrics <- function(cm) {
  safe <- function(x) {
    value <- as.numeric(x)
    ifelse(is.na(value), 0, value)
  }

  data.frame(
    Accuracy = 100 * safe(cm$overall["Accuracy"]),
    Precision = 100 * safe(cm$byClass["Pos Pred Value"]),
    Recall = 100 * safe(cm$byClass["Sensitivity"]),
    Specificity = 100 * safe(cm$byClass["Specificity"]),
    F1 = 100 * safe(cm$byClass["F1"]),
    Balanced_Accuracy = 100 * safe(cm$byClass["Balanced Accuracy"])
  )
}

get_pr_auc <- function(prob, actual_yes) {
  PRROC::pr.curve(
    scores.class0 = prob[actual_yes],
    scores.class1 = prob[!actual_yes],
    curve = FALSE
  )$auc.integral
}


# 10. C5.0 Decision Tree and Rule-Based Classification

set.seed(seed_value)

c50_original <- C50::C5.0(
  x = train_data %>% dplyr::select(-y),
  y = train_data$y,
  trials = 10
)

c50_over <- C50::C5.0(
  x = train_balanced %>% dplyr::select(-y),
  y = train_balanced$y,
  trials = 10
)

c50_importance <- C50::C5imp(c50_original, metric = "usage") %>%
  as.data.frame() %>%
  tibble::rownames_to_column("Predictor")

names(c50_importance)[2] <- "Importance"

c50_importance <- c50_importance %>%
  dplyr::arrange(dplyr::desc(Importance)) %>%
  dplyr::slice_head(n = 12)

p_c50_importance <- ggplot(c50_importance,
    aes(x = reorder(Predictor, Importance), y = Importance)) +
  geom_col(fill = "#285B80", width = 0.68) +
  coord_flip() +
  labs(title = "C5.0: Most-used predictors",
       subtitle = "Original training model | usage-based importance",
       x = NULL, y = "Usage importance (%)") +
  report_theme()
print(p_c50_importance)
if (show_diagnostics) report_table(c50_importance, "C5.0 predictor usage importance")

# Rule-based representation for course interpretation.
c50_rules <- C50::C5.0(
  x = train_data %>% dplyr::select(-y),
  y = train_data$y,
  rules = TRUE
)

# Full rule summary is presented once, in Appendix A.


# 11. Naive Bayes Classification

nb_original <- e1071::naiveBayes(
  y ~ .,
  data = train_data
)

nb_over <- e1071::naiveBayes(
  y ~ .,
  data = train_balanced
)


# 12.1 KNN Cross-Validation Helper

f1_from_predictions <- function(pred, actual) {
  tp <- sum(pred == "yes" & actual == "yes")
  fp <- sum(pred == "yes" & actual == "no")
  fn <- sum(pred == "no" & actual == "yes")

  precision <- if ((tp + fp) == 0) 0 else tp / (tp + fp)
  recall <- if ((tp + fn) == 0) 0 else tp / (tp + fn)

  if ((precision + recall) == 0) {
    return(0)
  }

  2 * precision * recall / (precision + recall)
}

knn_cv_tune <- function(
  data,
  k_values,
  oversample = FALSE,
  seed = 251
) {
  set.seed(seed)

  folds <- caret::createFolds(
    data$y,
    k = 5,
    returnTrain = FALSE
  )

  all_results <- data.frame()

  for (fold in seq_along(folds)) {
    validation_index <- folds[[fold]]

    cv_train <- data[-validation_index, , drop = FALSE]
    cv_valid <- data[validation_index, , drop = FALSE]

    dummy_cv <- caret::dummyVars(
      ~ .,
      data = cv_train %>% dplyr::select(-y),
      fullRank = TRUE
    )

    x_train_cv <- as.data.frame(
      predict(
        dummy_cv,
        cv_train %>% dplyr::select(-y)
      )
    )

    x_valid_cv <- as.data.frame(
      predict(
        dummy_cv,
        cv_valid %>% dplyr::select(-y)
      )
    )

    constant_cv <- which(vapply(x_train_cv, function(x) length(unique(x)) <= 1L, logical(1)))

    if (length(constant_cv) > 0) {
      x_train_cv <- x_train_cv[, -constant_cv, drop = FALSE]
      x_valid_cv <- x_valid_cv[, -constant_cv, drop = FALSE]
    }

    scale_cv <- caret::preProcess(
      x_train_cv,
      method = c("center", "scale")
    )

    x_train_cv <- predict(scale_cv, x_train_cv)
    x_valid_cv <- predict(scale_cv, x_valid_cv)

    # Match final preprocessing: learn encoding, feature filtering and scaling
    # on original fold training data; oversample the resulting rows only.
    cv_labels <- cv_train$y
    if (oversample) {
      no_idx <- which(cv_labels == "no")
      yes_idx <- which(cv_labels == "yes")
      set.seed(seed + fold)
      sampled_idx <- c(no_idx, sample(yes_idx, round(length(no_idx) / 2), replace = TRUE))
      sampled_idx <- sample(sampled_idx)
      x_train_cv <- x_train_cv[sampled_idx, , drop = FALSE]
      cv_labels <- cv_labels[sampled_idx]
    }

    for (k_value in k_values) {
      pred_cv <- class::knn(
        train = x_train_cv,
        test = x_valid_cv,
        cl = cv_labels,
        k = k_value
      )

      all_results <- dplyr::bind_rows(
        all_results,
        data.frame(
          Fold = fold,
          k = k_value,
          F1 = f1_from_predictions(pred_cv, cv_valid$y)
        )
      )
    }
  }

  all_results %>%
    dplyr::group_by(k) %>%
    dplyr::summarise(
      Mean_F1 = mean(F1),
      SD_F1 = sd(F1),
      .groups = "drop"
    ) %>%
    dplyr::arrange(k)
}


# 12.2 Tune K on Training Data Only

k_values <- c(3, 5, 7, 9, 11, 15, 21)

knn_cv_original <- knn_cv_tune(
  train_data,
  k_values,
  oversample = FALSE,
  seed = seed_value
)

knn_cv_over <- knn_cv_tune(
  train_data,
  k_values,
  oversample = TRUE,
  seed = seed_value
)

best_knn_k_original <- knn_cv_original$k[
  which.max(knn_cv_original$Mean_F1)
]

best_knn_k_over <- knn_cv_over$k[
  which.max(knn_cv_over$Mean_F1)
]

knn_tuning_plot <- dplyr::bind_rows(
  knn_cv_original %>%
    dplyr::mutate(Training = "Original"),
  knn_cv_over %>%
    dplyr::mutate(Training = "Oversampled")
)

knn_selected <- knn_tuning_plot %>%
  dplyr::filter((Training == "Original" & k == best_knn_k_original) |
                (Training == "Oversampled" & k == best_knn_k_over))

report_table(knn_selected %>%
  dplyr::transmute(Training, `Selected K` = k, `Mean CV F1` = pct(Mean_F1),
                   `CV F1 SD (pp)` = round(100 * SD_F1, 1)),
  "KNN: optimal neighbor counts from five-fold training cross-validation")

if (show_diagnostics) report_table(knn_tuning_plot, "Full KNN tuning results", digits = 4)

p_knn_tuning <- ggplot(
  knn_tuning_plot,
  aes(k, Mean_F1, color = Training)
) +
  geom_line(linewidth = 1) +
  geom_point(size = 2.7) +
  geom_point(data = knn_selected, shape = 21, fill = "white", size = 4, stroke = 1.4) +
  scale_color_manual(values = strategy_colors) +
  scale_x_continuous(breaks = k_values) +
  scale_y_continuous(labels = scales::label_percent(accuracy = 1),
                     expand = expansion(mult = c(0.12, 0.15))) +
  labs(
    title = "KNN: choosing the number of neighbors",
    subtitle = "Five-fold training CV | outlined points = selected K",
    x = "Number of neighbors (K)",
    y = "Mean cross-validated F1",
    color = "Training Strategy"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(face = "bold"),
    legend.position = "bottom"
  )

print(p_knn_tuning)


# 12.3 Final Numeric Encoding and KNN Models

dummy_final <- caret::dummyVars(
  ~ .,
  data = train_data %>% dplyr::select(-y),
  fullRank = TRUE
)

x_train <- as.data.frame(
  predict(
    dummy_final,
    train_data %>% dplyr::select(-y)
  )
)

x_over <- as.data.frame(
  predict(
    dummy_final,
    train_balanced %>% dplyr::select(-y)
  )
)

constant_final <- which(vapply(x_train, function(x) length(unique(x)) <= 1L, logical(1)))

if (length(constant_final) > 0) {
  x_train <- x_train[, -constant_final, drop = FALSE]
  x_over <- x_over[, -constant_final, drop = FALSE]
}

scale_final <- caret::preProcess(
  x_train,
  method = c("center", "scale")
)

x_train_scaled <- as.data.frame(predict(scale_final, x_train))
x_over_scaled <- as.data.frame(predict(scale_final, x_over))


# 13. Linear Discriminant Analysis

lda_train <- as.matrix(x_train_scaled)
lda_over <- as.matrix(x_over_scaled)

# Remove columns with no within-class variation in either training strategy.
within_class_sd <- function(x, y) {
  residuals <- x
  for (level in levels(y)) {
    idx <- which(y == level)
    residuals[idx, ] <- sweep(x[idx, , drop = FALSE], 2,
                               colMeans(x[idx, , drop = FALSE]), "-")
  }
  apply(residuals, 2, stats::sd)
}

keep_lda <- which(within_class_sd(lda_train, train_data$y) > 1e-4 &
                  within_class_sd(lda_over, train_balanced$y) > 1e-4)
stopifnot(length(keep_lda) > 0L)

# Check the pooled within-class design (the covariance LDA actually uses).
within_class_center <- function(x, y) {
  for (level in levels(y)) {
    idx <- which(y == level)
    x[idx, ] <- sweep(x[idx, , drop = FALSE], 2,
                       colMeans(x[idx, , drop = FALSE]), "-")
  }
  x
}
for (strategy in c("original", "oversampled")) {
  x_fit <- if (strategy == "original") lda_train else lda_over
  labels_fit <- if (strategy == "original") train_data$y else train_balanced$y
  if (length(keep_lda) > 1L) {
    dependent <- caret::findLinearCombos(
      within_class_center(x_fit[, keep_lda, drop = FALSE], labels_fit)
    )$remove
    if (length(dependent) > 0L) keep_lda <- keep_lda[-dependent]
  }
}
stopifnot(length(keep_lda) > 0L)
lda_train <- lda_train[, keep_lda, drop = FALSE]
lda_over <- lda_over[, keep_lda, drop = FALSE]
if (show_diagnostics) cat("LDA predictors retained:", length(keep_lda), "\n")

lda_original <- MASS::lda(
  x = lda_train,
  grouping = train_data$y
)

lda_oversampled <- MASS::lda(
  x = lda_over,
  grouping = train_balanced$y
)


# 14.1 Validation Scores for All Eight Models

# Shared numeric feature mapping, learned from the original training set only.
encode_new_data <- function(new_data) {
  x <- as.data.frame(predict(dummy_final, new_data %>% dplyr::select(-y)))
  if (length(constant_final) > 0L) x <- x[, -constant_final, drop = FALSE]
  as.data.frame(predict(scale_final, x))
}

lda_new_matrix <- function(x) {
  as.matrix(x)[, keep_lda, drop = FALSE]
}

# class::knn returns the winning-class vote share, not always the yes share.
knn_yes_scores <- function(x_fit, labels_fit, x_new, k, seed) {
  set.seed(seed)
  pred <- class::knn(train = x_fit, test = x_new, cl = labels_fit,
                     k = k, prob = TRUE)
  vote <- attr(pred, "prob")
  ifelse(pred == "yes", vote, 1 - vote)
}

x_validation_scaled <- encode_new_data(validation_data)
lda_validation <- lda_new_matrix(x_validation_scaled)
validation_predictors <- validation_data %>% dplyr::select(-y)

validation_scores <- list(
  "C5.0 - Original" = predict(c50_original, validation_predictors, type = "prob")[, "yes"],
  "C5.0 - Oversampled" = predict(c50_over, validation_predictors, type = "prob")[, "yes"],
  "Naive Bayes - Original" = predict(nb_original, validation_predictors, type = "raw")[, "yes"],
  "Naive Bayes - Oversampled" = predict(nb_over, validation_predictors, type = "raw")[, "yes"],
  "KNN - Original" = knn_yes_scores(x_train_scaled, train_data$y, x_validation_scaled,
                                    best_knn_k_original, seed_value),
  "KNN - Oversampled" = knn_yes_scores(x_over_scaled, train_balanced$y, x_validation_scaled,
                                       best_knn_k_over, seed_value),
  "LDA - Original" = predict(lda_original, newdata = lda_validation)$posterior[, "yes"],
  "LDA - Oversampled" = predict(lda_oversampled, newdata = lda_validation)$posterior[, "yes"]
)

check_scores <- function(score_list, actual) {
  stopifnot(length(score_list) > 0L, all(actual %in% c("no", "yes")))
  for (nm in names(score_list)) {
    p <- score_list[[nm]]
    if (length(p) != length(actual) || any(!is.finite(p)) || any(p < -1e-10 | p > 1 + 1e-10)) {
      stop(paste("Invalid or incomplete subscription scores for", nm))
    }
  }
  invisible(TRUE)
}
check_scores(validation_scores, validation_data$y)


# 14.2 Search Thresholds and Select the Model

threshold_metrics <- function(scores, actual, threshold) {
  predicted_yes <- scores >= threshold
  observed_yes <- actual == "yes"
  tp <- sum(predicted_yes & observed_yes)
  fp <- sum(predicted_yes & !observed_yes)
  fn <- sum(!predicted_yes & observed_yes)
  tn <- sum(!predicted_yes & !observed_yes)
  safe_ratio <- function(num, den) if (den == 0) 0 else num / den
  precision <- safe_ratio(tp, tp + fp)
  recall <- safe_ratio(tp, tp + fn)
  specificity <- safe_ratio(tn, tn + fp)
  data.frame(
    Threshold = threshold,
    Accuracy = safe_ratio(tp + tn, tp + fp + fn + tn),
    Precision = precision,
    Recall = recall,
    Specificity = specificity,
    F1 = safe_ratio(2 * tp, 2 * tp + fp + fn),
    Balanced_Accuracy = (recall + specificity) / 2,
    Predicted_Yes = tp + fp,
    TP = tp, FP = fp, FN = fn, TN = tn
  )
}

threshold_grid <- seq(0, 1, by = 0.01)
validation_threshold_results <- dplyr::bind_rows(lapply(names(validation_scores), function(nm) {
  dplyr::bind_rows(lapply(threshold_grid, function(t) {
    threshold_metrics(validation_scores[[nm]], validation_data$y, t)
  })) %>% dplyr::mutate(Model_Training = nm)
}))

# Rank on unrounded values, with a deterministic tie-breaking policy.
validation_best <- validation_threshold_results %>%
  dplyr::group_by(Model_Training) %>%
  dplyr::arrange(dplyr::desc(F1), dplyr::desc(Precision), dplyr::desc(Threshold), .by_group = TRUE) %>%
  dplyr::slice_head(n = 1) %>%
  dplyr::ungroup() %>%
  dplyr::arrange(dplyr::desc(F1), dplyr::desc(Precision), dplyr::desc(Threshold), Model_Training)

selected_model_name <- validation_best$Model_Training[1]
selected_threshold <- validation_best$Threshold[1]

validation_display <- validation_best %>%
  dplyr::transmute(
    Configuration = ifelse(Model_Training == selected_model_name,
                           paste0(Model_Training, " [selected]"), Model_Training),
    Cutoff = sprintf("%.2f", Threshold),
    Precision = pct(Precision), Recall = pct(Recall),
    F1 = pct(F1), `Balanced acc.` = pct(Balanced_Accuracy)
  )
report_table(validation_display,
             "Validation model selection - sorted by F1; selected configuration and cutoff are locked")
cat(sprintf("Selected model: %s | cutoff: %.2f | validation F1: %s\n",
            selected_model_name, selected_threshold, pct(validation_best$F1[1])))


# 14.3 Threshold Curve for the Selected Model

selected_threshold_curve <- validation_threshold_results %>%
  dplyr::filter(Model_Training == selected_model_name) %>%
  dplyr::select(Threshold, Precision, Recall, F1) %>%
  tidyr::pivot_longer(-Threshold, names_to = "Metric", values_to = "Value")

p_threshold <- ggplot(selected_threshold_curve, aes(Threshold, Value, color = Metric)) +
  geom_line(linewidth = 1) +
  geom_vline(xintercept = 0.50, linetype = "dotted", color = "grey45") +
  geom_vline(xintercept = selected_threshold, linetype = "dashed", color = "#173F5B") +
  geom_point(data = subset(selected_threshold_curve, Metric == "F1" &
                             abs(Threshold - selected_threshold) < 1e-9),
             size = 3, show.legend = FALSE) +
  scale_color_manual(values = c("F1" = "#D18B37", "Precision" = "#159A9C",
                                 "Recall" = "#285B80")) +
  scale_x_continuous(breaks = seq(0, 1, 0.1)) +
  scale_y_continuous(labels = scales::label_percent(), limits = c(0, 1)) +
  labs(title = paste("Validation cutoff:", selected_model_name),
       subtitle = sprintf("Dashed = chosen cutoff %.2f | dotted = default 0.50 | best F1 = %s",
                          selected_threshold, pct(validation_best$F1[1])),
       x = "Classification threshold", y = "Performance", color = NULL) +
  report_theme()
print(p_threshold)


# 14.4 Conservative Pre-Contact Feature Comparison

current_campaign_fields <- c("campaign", "contact", "day", "month")
precontact_fields <- setdiff(names(train_data), c("y", current_campaign_fields))
stopifnot(!"duration" %in% precontact_fields, length(precontact_fields) == 11L)

primary_rng_state <- .Random.seed
set.seed(seed_value)
c50_precontact <- C50::C5.0(
  x = train_data[, precontact_fields, drop = FALSE],
  y = train_data$y, trials = 10
)
precontact_scores <- predict(c50_precontact,
  validation_data[, precontact_fields, drop = FALSE], type = "prob")[, "yes"]
check_scores(list(Precontact = precontact_scores), validation_data$y)

precontact_curve <- dplyr::bind_rows(lapply(threshold_grid, function(t) {
  threshold_metrics(precontact_scores, validation_data$y, t)
}))
precontact_best <- precontact_curve %>%
  dplyr::arrange(dplyr::desc(F1), dplyr::desc(Precision), dplyr::desc(Threshold)) %>%
  dplyr::slice_head(n = 1)
retrospective_best <- validation_best %>%
  dplyr::filter(Model_Training == "C5.0 - Original")

precontact_comparison <- dplyr::bind_rows(
  retrospective_best %>% dplyr::mutate(Scenario = "Observed campaign (15)",
    PR_AUC = get_pr_auc(validation_scores[["C5.0 - Original"]], validation_data$y == "yes")),
  precontact_best %>% dplyr::mutate(Scenario = "Pre-contact features (11)",
    PR_AUC = get_pr_auc(precontact_scores, validation_data$y == "yes"))
)
report_table(precontact_comparison %>% dplyr::transmute(
  Scenario, Cutoff = sprintf("%.2f", Threshold), F1 = pct(F1),
  Precision = pct(Precision), Recall = pct(Recall), `PR-AUC` = pct(PR_AUC)),
  "Feature availability sensitivity - validation data only")
precontact_auc_gap <- 100 * (precontact_comparison$PR_AUC[2] -
                             precontact_comparison$PR_AUC[1])


# 14.5 Permutation Importance for the Original-Data C5.0 Model

set.seed(seed_value + 20L)
perm_x <- validation_data %>% dplyr::select(-y)
perm_actual <- validation_data$y == "yes"
perm_base <- get_pr_auc(validation_scores[["C5.0 - Original"]], perm_actual)
permutation_importance <- dplyr::bind_rows(lapply(names(perm_x), function(v) {
  losses <- replicate(10, {
    shuffled <- perm_x
    shuffled[[v]] <- sample(shuffled[[v]])
    p <- predict(c50_original, shuffled, type = "prob")[, "yes"]
    perm_base - get_pr_auc(p, perm_actual)
  })
  data.frame(Predictor = v, Mean_Loss = mean(losses), SD_Loss = sd(losses))
})) %>% dplyr::arrange(dplyr::desc(Mean_Loss))

report_table(dplyr::slice_head(permutation_importance, n = 5) %>%
  dplyr::transmute(Predictor, `Mean PR-AUC drop (pp)` = 100 * Mean_Loss,
                   `Shuffle SD (pp)` = 100 * SD_Loss),
  "Top five predictors by validation permutation importance")

p_perm <- ggplot(permutation_importance,
  aes(x = reorder(Predictor, Mean_Loss), y = 100 * Mean_Loss)) +
  geom_col(fill = "#285B80", width = 0.68) +
  geom_hline(yintercept = 0, color = "grey40") +
  coord_flip() +
  labs(title = "C5.0 permutation importance", subtitle = "Original model | 10 validation shuffles per predictor",
       x = NULL, y = "Mean decrease in PR-AUC (percentage points)") +
  report_theme()
print(p_perm)
# Restore the RNG state before the additional diagnostics.
.Random.seed <- primary_rng_state


# 15.1 Score the Test Set with the Locked Models

actual_yes <- test_data$y == "yes"
x_test_scaled <- encode_new_data(test_data)
lda_test <- lda_new_matrix(x_test_scaled)
c50_pred_o <- predict(
  c50_original,
  test_data %>% dplyr::select(-y),
  type = "class"
)

c50_pred_b <- predict(
  c50_over,
  test_data %>% dplyr::select(-y),
  type = "class"
)

c50_prob_o <- predict(
  c50_original,
  test_data %>% dplyr::select(-y),
  type = "prob"
)[, "yes"]

c50_prob_b <- predict(
  c50_over,
  test_data %>% dplyr::select(-y),
  type = "prob"
)[, "yes"]

cm_c50_o <- caret::confusionMatrix(
  c50_pred_o,
  test_data$y,
  positive = "yes"
)

cm_c50_b <- caret::confusionMatrix(
  c50_pred_b,
  test_data$y,
  positive = "yes"
)


test_predictors <- test_data %>% dplyr::select(-y)
nb_pred_o <- predict(nb_original, test_predictors, type = "class")
nb_pred_b <- predict(nb_over, test_predictors, type = "class")

nb_prob_o <- predict(nb_original, test_predictors, type = "raw")[, "yes"]
nb_prob_b <- predict(nb_over, test_predictors, type = "raw")[, "yes"]

cm_nb_o <- caret::confusionMatrix(
  nb_pred_o,
  test_data$y,
  positive = "yes"
)

cm_nb_b <- caret::confusionMatrix(
  nb_pred_b,
  test_data$y,
  positive = "yes"
)


set.seed(seed_value)
knn_pred_o <- class::knn(
  train = x_train_scaled,
  test = x_test_scaled,
  cl = train_data$y,
  k = best_knn_k_original,
  prob = TRUE
)

knn_vote_o <- attr(knn_pred_o, "prob")
knn_prob_o <- ifelse(
  knn_pred_o == "yes",
  knn_vote_o,
  1 - knn_vote_o
)

set.seed(seed_value)
knn_pred_b <- class::knn(
  train = x_over_scaled,
  test = x_test_scaled,
  cl = train_balanced$y,
  k = best_knn_k_over,
  prob = TRUE
)

knn_vote_b <- attr(knn_pred_b, "prob")
knn_prob_b <- ifelse(
  knn_pred_b == "yes",
  knn_vote_b,
  1 - knn_vote_b
)

cm_knn_o <- caret::confusionMatrix(
  knn_pred_o,
  test_data$y,
  positive = "yes"
)

cm_knn_b <- caret::confusionMatrix(
  knn_pred_b,
  test_data$y,
  positive = "yes"
)


lda_o <- predict(lda_original, newdata = lda_test)
lda_b <- predict(lda_oversampled, newdata = lda_test)

cm_lda_o <- caret::confusionMatrix(
  lda_o$class,
  test_data$y,
  positive = "yes"
)

cm_lda_b <- caret::confusionMatrix(
  lda_b$class,
  test_data$y,
  positive = "yes"
)


# Keep a single named collection for all downstream ranking evaluations.
test_scores <- list(
  "C5.0 - Original" = c50_prob_o,
  "C5.0 - Oversampled" = c50_prob_b,
  "Naive Bayes - Original" = nb_prob_o,
  "Naive Bayes - Oversampled" = nb_prob_b,
  "KNN - Original" = knn_prob_o,
  "KNN - Oversampled" = knn_prob_b,
  "LDA - Original" = lda_o$posterior[, "yes"],
  "LDA - Oversampled" = lda_b$posterior[, "yes"]
)
check_scores(test_scores, test_data$y)
stopifnot(identical(names(validation_scores), names(test_scores)))


# 15.2 Consolidated Model Comparison

# Native/default comparisons are retained for optional diagnostics only.
add_result <- function(model, training, cm, prob) {
  dplyr::bind_cols(
    data.frame(Model = model, Training = training),
    get_metrics(cm),
    data.frame(PR_AUC = get_pr_auc(prob, actual_yes))
  )
}

final_results <- dplyr::bind_rows(
  add_result("C5.0", "Original", cm_c50_o, c50_prob_o),
  add_result("C5.0", "Oversampled", cm_c50_b, c50_prob_b),
  add_result("Naive Bayes", "Original", cm_nb_o, nb_prob_o),
  add_result("Naive Bayes", "Oversampled", cm_nb_b, nb_prob_b),
  add_result("KNN", "Original", cm_knn_o, knn_prob_o),
  add_result("KNN", "Oversampled", cm_knn_b, knn_prob_b),
  add_result("LDA", "Original", cm_lda_o, lda_o$posterior[, "yes"]),
  add_result("LDA", "Oversampled", cm_lda_b, lda_b$posterior[, "yes"])
) %>%
  dplyr::mutate(Model_Training = paste(Model, Training, sep = " - "))

baseline_accuracy <- 100 * mean(test_data$y == "no")
baseline_pr_auc <- mean(test_data$y == "yes")

# Fair comparison: each configuration uses its own threshold chosen on
# validation, BEFORE any test results are examined.
optimized_test_results <- dplyr::bind_rows(lapply(seq_len(nrow(validation_best)), function(i) {
  nm <- validation_best$Model_Training[i]
  threshold_metrics(test_scores[[nm]], test_data$y, validation_best$Threshold[i]) %>%
    dplyr::mutate(Model_Training = nm,
                  Validation_F1 = validation_best$F1[i],
                  PR_AUC = final_results$PR_AUC[match(nm, final_results$Model_Training)],
                  Selected = nm == selected_model_name)
})) %>%
  dplyr::left_join(
    final_results %>% dplyr::select(Model_Training, Model, Training),
    by = "Model_Training"
  )

stopifnot(nrow(optimized_test_results) == 8L,
          sum(optimized_test_results$Selected) == 1L,
          !anyNA(optimized_test_results$PR_AUC),
          identical(optimized_test_results$Model_Training, validation_best$Model_Training))

model_comparison_table <- optimized_test_results %>%
  dplyr::transmute(
    Configuration = ifelse(Selected, paste0(Model_Training, " [selected]"), Model_Training),
    Cutoff = sprintf("%.2f", Threshold),
    F1 = pct(F1),
    Precision = pct(Precision),
    Recall = pct(Recall),
    `PR-AUC` = pct(PR_AUC),
    `Balanced acc.` = pct(Balanced_Accuracy),
    Accuracy = pct(Accuracy),
    Specificity = pct(Specificity)
  )

report_table(model_comparison_table,
  "PRIMARY COMPARISON - all eight configurations on the test set at their validation-selected cutoffs")

report_table(data.frame(
  Reference = c("Always predict No", "Random ranking"),
  Metric = c("Accuracy", "PR-AUC (prevalence reference)"),
  Value = c(pct100(baseline_accuracy), pct(baseline_pr_auc))
), "Baselines - why accuracy alone is insufficient")

# Same-scale comparison, emphasizing the two primary statistical metrics.
model_plot <- optimized_test_results %>%
  dplyr::mutate(Model = factor(Model, levels = names(algorithm_colors))) %>%
  dplyr::select(Model, Training, F1, PR_AUC) %>%
  tidyr::pivot_longer(cols = c(F1, PR_AUC), names_to = "Metric", values_to = "Value") %>%
  dplyr::mutate(Metric = factor(Metric, levels = c("F1", "PR_AUC"),
                                 labels = c("F1 at locked cutoff", "PR-AUC")))

p_model_comparison <- ggplot(model_plot, aes(Model, Value, fill = Training)) +
  geom_col(position = position_dodge(width = 0.78), width = 0.68) +
  geom_text(aes(label = pct(Value)), position = position_dodge(width = 0.78),
            vjust = -0.35, size = 3.1, color = "#173F5B") +
  facet_wrap(~ Metric, ncol = 1) +
  scale_fill_manual(values = strategy_colors) +
  scale_y_continuous(labels = scales::label_percent(), breaks = seq(0, 1, 0.2),
                     limits = c(0, 1), expand = expansion(mult = c(0, 0.04))) +
  labs(title = "Classification model comparison",
       subtitle = "Untouched test set | same scale for both metrics | thresholds fixed on validation",
       x = NULL, y = "Score", fill = NULL) +
  report_theme()
print(p_model_comparison)

# Optional technical detail: keep native comparison and all confusion counts
# in compact tables instead of eight separate console matrices.
if (show_diagnostics) {
  report_table(final_results %>%
    dplyr::transmute(Model, Training, F1 = pct100(F1), Precision = pct100(Precision),
      Recall = pct100(Recall), `PR-AUC` = pct(PR_AUC),
      `Balanced acc.` = pct100(Balanced_Accuracy), Accuracy = pct100(Accuracy),
      Specificity = pct100(Specificity)),
    "Supplementary: native/default classifier decisions (not used to select the model)")
  report_table(optimized_test_results %>%
    dplyr::select(Model_Training, Threshold, TP, FP, FN, TN, Predicted_Yes),
    "Supplementary: test confusion counts at validation-selected cutoffs")
}


# 15.3 Evaluate the Locked Threshold on the Test Set

selected_test_scores <- test_scores[[selected_model_name]]

# Compare a fixed 0.50 reference with the validation-selected threshold.
# Both rows use exactly the same held-out scores and observations.
threshold_test_comparison <- dplyr::bind_rows(
  threshold_metrics(selected_test_scores, test_data$y, 0.50) %>%
    dplyr::mutate(Strategy = "Fixed cutoff 0.50"),
  threshold_metrics(selected_test_scores, test_data$y, selected_threshold) %>%
    dplyr::mutate(Strategy = "Validation-selected cutoff")
) %>% dplyr::select(Strategy, dplyr::everything())

report_table(threshold_test_comparison %>%
  dplyr::transmute(Strategy, Cutoff = sprintf("%.2f", Threshold),
    Precision = pct(Precision), Recall = pct(Recall), F1 = pct(F1),
    `Balanced acc.` = pct(Balanced_Accuracy),
    `Predicted yes` = scales::comma(Predicted_Yes)),
  paste("Effect of threshold optimization on held-out data:", selected_model_name))

selected_test_pred <- factor(ifelse(selected_test_scores >= selected_threshold, "yes", "no"),
                             levels = c("no", "yes"))
best_cm <- caret::confusionMatrix(selected_test_pred, test_data$y, positive = "yes")

cm_df <- as.data.frame(best_cm$table)
names(cm_df) <- c("Prediction", "Actual", "Count")
cm_df <- cm_df %>% dplyr::mutate(
  Classification = ifelse(Prediction == Actual, "Correct", "Incorrect"),
  Meaning = dplyr::case_when(
    Prediction == "yes" & Actual == "yes" ~ "True positive",
    Prediction == "yes" & Actual == "no" ~ "False positive",
    Prediction == "no" & Actual == "yes" ~ "False negative",
    TRUE ~ "True negative"
  ),
  Label = paste0(Meaning, "\n", scales::comma(Count)),
  Prediction = factor(Prediction, levels = c("no", "yes")),
  Actual = factor(Actual, levels = c("no", "yes"))
)

p_final_cm <- ggplot(cm_df, aes(x = Actual, y = Prediction, fill = Classification)) +
  geom_tile(color = "white", linewidth = 3) +
  geom_text(aes(label = Label), fontface = "bold", size = 4.6, color = "#173F5B") +
  scale_fill_manual(values = c("Correct" = "#B4DBD5", "Incorrect" = "#F6D4C5")) +
  scale_x_discrete(labels = c("no" = "No subscription", "yes" = "Subscribed")) +
  scale_y_discrete(labels = c("no" = "Predict no", "yes" = "Predict yes")) +
  coord_equal() +
  labs(title = paste("Final confusion matrix:", selected_model_name),
       subtitle = sprintf("Test data | locked cutoff %.2f", selected_threshold),
       x = "Actual outcome", y = "Model decision", fill = NULL) +
  report_theme() + theme(panel.grid = element_blank())
print(p_final_cm)


# 16. Precision–Recall Curves

# PRROC uses class0 for the positive class (subscribers).
pr_curve_data <- dplyr::bind_rows(lapply(names(test_scores), function(nm) {
  p <- test_scores[[nm]]
  pr <- PRROC::pr.curve(scores.class0 = p[actual_yes],
                        scores.class1 = p[!actual_yes], curve = TRUE)
  data.frame(Recall = pr$curve[, 1], Precision = pr$curve[, 2],
             Model_Training = nm,
             Curve_Label = paste0(nm, " (", sprintf("%.3f", pr$auc.integral), ")"))
})) %>%
  dplyr::left_join(final_results %>% dplyr::select(Model_Training, Model, Training),
                   by = "Model_Training") %>%
  dplyr::mutate(Training = factor(Training, levels = c("Original", "Oversampled")))

# Split curves into training-strategy panels to make four algorithms legible.
operating_point <- threshold_metrics(selected_test_scores, test_data$y, selected_threshold) %>%
  dplyr::mutate(Training = factor(
    final_results$Training[match(selected_model_name, final_results$Model_Training)],
    levels = c("Original", "Oversampled")))

p_pr <- ggplot(pr_curve_data, aes(Recall, Precision, color = Model)) +
  geom_path(linewidth = 0.85, alpha = 0.92) +
  geom_hline(yintercept = baseline_pr_auc, linetype = "dashed", color = "grey35") +
  geom_point(data = operating_point, aes(Recall, Precision), inherit.aes = FALSE,
             shape = 21, fill = "white", color = "black", size = 3.5, stroke = 1.1) +
  facet_wrap(~ Training, nrow = 1) +
  scale_color_manual(values = algorithm_colors) +
  scale_x_continuous(labels = scales::label_percent(), breaks = seq(0, 1, 0.25), limits = c(0, 1)) +
  scale_y_continuous(labels = scales::label_percent(), breaks = seq(0, 1, 0.25), limits = c(0, 1)) +
  labs(title = "Precision–recall curves by training strategy",
       subtitle = paste0("Test data | dashed = random baseline (", pct(baseline_pr_auc),
                         ") | circle = locked model and cutoff"),
       x = "Recall (subscribers captured)", y = "Precision", color = NULL) +
  report_theme() +
  theme(panel.grid.major.x = element_line(color = "grey92"),
        panel.spacing = grid::unit(1.0, "lines"))
print(p_pr)


# 17.1 Construct a Tie-Aware Ranking Table

# Group equal scores before accumulating counts. KNN in particular can have
# many ties. Within a tied block, expected gains assume random tie-breaking,
# preventing the original row order or outcome labels from breaking ties.
score_blocks <- data.frame(Score = selected_test_scores, Actual_Yes = actual_yes) %>%
  dplyr::group_by(Score) %>%
  dplyr::summarise(Customers = dplyr::n(), Subscribers = sum(Actual_Yes), .groups = "drop") %>%
  dplyr::arrange(dplyr::desc(Score)) %>%
  dplyr::mutate(Cumulative_Customers = cumsum(Customers),
                Cumulative_Subscribers = cumsum(Subscribers))

n_test <- nrow(test_data)
n_subscribers <- sum(actual_yes)
stopifnot(n_subscribers > 0L, n_subscribers < n_test,
          sum(score_blocks$Customers) == n_test,
          sum(score_blocks$Subscribers) == n_subscribers)

# Linear interpolation within a tied score block = expected capture if its
# customers are randomly ordered. At block boundaries the counts are exact.
expected_subscribers <- function(n_contact) {
  stats::approx(x = c(0, score_blocks$Cumulative_Customers),
                y = c(0, score_blocks$Cumulative_Subscribers),
                xout = n_contact, method = "linear", ties = "ordered")$y
}

# Use integer contact budgets, including exactly zero and all test customers.
plot_budgets <- sort(unique(c(0L, round(seq(0.01, 1, by = 0.01) * n_test), n_test)))
gains_lift_data <- data.frame(
  Customers_Contacted = plot_budgets,
  Population_Fraction = plot_budgets / n_test,
  Expected_Subscribers = expected_subscribers(plot_budgets)
) %>% dplyr::mutate(
  Cumulative_Gain = Expected_Subscribers / n_subscribers,
  Cumulative_Lift = ifelse(Population_Fraction > 0, Cumulative_Gain / Population_Fraction, NA_real_)
)

stopifnot(abs(tail(gains_lift_data$Cumulative_Gain, 1) - 1) < 1e-10,
          abs(tail(gains_lift_data$Cumulative_Lift, 1) - 1) < 1e-10)


# 17.2 Cumulative Gains Chart

p_gains <- ggplot(gains_lift_data, aes(Population_Fraction, Cumulative_Gain)) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "grey40") +
  geom_line(color = "#176B87", linewidth = 1.2) +
  scale_x_continuous(labels = scales::label_percent(), breaks = seq(0, 1, 0.2), limits = c(0, 1)) +
  scale_y_continuous(labels = scales::label_percent(), breaks = seq(0, 1, 0.2), limits = c(0, 1)) +
  labs(title = "Cumulative Gains Chart",
       subtitle = paste(selected_model_name, "| Dashed = random targeting"),
       x = "Cumulative share of customers contacted", y = "Cumulative share of subscribers captured") +
  theme_minimal() + theme(plot.title = element_text(face = "bold"))
print(p_gains)


# 17.3 Cumulative Lift Chart

p_lift <- gains_lift_data %>%
  dplyr::filter(Population_Fraction > 0) %>%
  ggplot(aes(Population_Fraction, Cumulative_Lift)) +
  geom_hline(yintercept = 1, linetype = "dashed", color = "grey40") +
  geom_line(color = "#7B3294", linewidth = 1.2) +
  scale_x_continuous(labels = scales::label_percent(), breaks = seq(0, 1, 0.2), limits = c(0, 1)) +
  labs(title = "Cumulative Lift Chart",
       subtitle = paste(selected_model_name, "| Dashed = random targeting (lift = 1)"),
       x = "Cumulative share of customers contacted", y = "Cumulative lift (times random)") +
  theme_minimal() + theme(plot.title = element_text(face = "bold"))
print(p_lift)


# 17.4 Campaign Budget and Resource Comparison

budget_fractions <- c(0.10, 0.20, 0.30, 0.50, 1.00)
budget_counts <- round(budget_fractions * n_test)
budget_capture <- data.frame(
  Budget = budget_fractions,
  Contacts = budget_counts,
  Model_Subscribers = expected_subscribers(budget_counts),
  Random_Subscribers = budget_counts / n_test * n_subscribers
) %>% dplyr::mutate(
  Gain = Model_Subscribers / n_subscribers,
  Response_Rate = Model_Subscribers / Contacts,
  Lift = Model_Subscribers / Random_Subscribers
)
report_table(budget_capture %>% dplyr::transmute(
  Budget = pct(Budget), Contacts,
  `Model yes` = round(Model_Subscribers, 1),
  `Random yes` = round(Random_Subscribers, 1),
  Capture = pct(Gain), Lift = round(Lift, 2)),
  "Historical subscriber capture at alternative contact budgets")

budget20 <- budget_capture[budget_capture$Budget == 0.20, ]

# Illustrative assumptions only; the dataset has no actual cost or revenue data.
contact_cost_eur <- 3
subscription_contribution_eur <- 50
budget_financial <- budget_capture %>% dplyr::mutate(
  Contact_Cost = Contacts * contact_cost_eur,
  Model_Contribution = Model_Subscribers * subscription_contribution_eur - Contact_Cost,
  Random_Contribution = Random_Subscribers * subscription_contribution_eur - Contact_Cost
)
report_table(budget_financial %>% dplyr::transmute(
  Budget = pct(Budget), `Contact cost (EUR)` = round(Contact_Cost),
  `Model net (EUR)` = round(Model_Contribution),
  `Random net (EUR)` = round(Random_Contribution)),
  "Illustrative contribution scenario (EUR 3 per contact; EUR 50 per captured subscriber)")


# 18. Final Analysis Summary

winner_test <- optimized_test_results %>% dplyr::filter(Selected)
report_table(data.frame(
  Finding = c("Selected classifier", "Validation-selected cutoff", "Validation F1",
    "Test F1", "Test precision", "Test recall", "Test PR-AUC",
    "Test balanced accuracy", "K-Means clusters", "KNN K (original / oversampled)",
    "Apriori rules retained"),
  Result = c(selected_model_name, sprintf("%.2f", selected_threshold),
    pct(validation_best$F1[1]), pct(winner_test$F1), pct(winner_test$Precision),
    pct(winner_test$Recall), pct(winner_test$PR_AUC), pct(winner_test$Balanced_Accuracy),
    best_cluster_k, paste(best_knn_k_original, best_knn_k_over, sep = " / "),
    length(subscription_rules))
), "Final project findings - all results calculated from the current run")


# Appendix A. Actual C5.0 If-Then Rules

print(summary(c50_rules))


# Appendix B. Reproducibility

sessionInfo()
